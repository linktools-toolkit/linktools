#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Construct explicit MCP transports and bridge workspace-owned stdio bytes."""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, TYPE_CHECKING

import anyio
from fastmcp.client.transports import (
    ClientTransport,
    SSETransport,
    StdioTransport,
    StreamableHttpTransport,
)
from mcp import ClientSession
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCMessage
from pydantic import TypeAdapter

from ..errors import AIError, ErrorCode
from ..spec import MCPServerSpec

from ..workspace import (
    WorkspaceResource,
    WorkspaceResourcePath,
    WorkspaceStdioProcess,
    SupportsStdio,
)


if TYPE_CHECKING:
    from pydantic_ai.workspaces import WorkspaceBackend

_JSON_RPC_MESSAGE_ADAPTER = TypeAdapter(JSONRPCMessage)


def _create_mcp_transport(
    server: MCPServerSpec,
    *,
    workspace_backend: "WorkspaceBackend | None",
    host_cwd: str | None,
    args: tuple[str | WorkspaceResourcePath, ...] = (),
    resources: tuple[WorkspaceResource, ...] = (),
    cwd_resource_id: str | None = None,
) -> ClientTransport:
    if server.transport == "streamable-http":
        return StreamableHttpTransport(
            server.url,
            headers=dict(server.headers) or None,
        )
    if server.transport == "sse":
        options = (
            {} if server.read_timeout is None
            else {"sse_read_timeout": server.read_timeout}
        )
        return SSETransport(
            server.url,
            headers=dict(server.headers) or None,
            **options,
        )
    if server.transport != "stdio" or server.command is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "mcp_transport", "reason": "stdio_transport_or_command_missing"},
        )
    if workspace_backend is not None:
        if not isinstance(workspace_backend, SupportsStdio):
            raise AIError(ErrorCode.SANDBOX_UNAVAILABLE)
        return _WorkspaceMCPTransport(
            workspace_backend,
            server.command,
            args,
            resources,
            server.env,
            cwd_resource_id=cwd_resource_id,
        )
    if host_cwd is None:
        raise AIError(
            ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
            safe_details={"reason": "mcp_cwd_unavailable"},
        )
    return StdioTransport(
        server.command,
        list(args),
        cwd=host_cwd,
        env=dict(server.env) or None,
    )


class _WorkspaceMCPTransport(ClientTransport):
    """Borrow a workspace backend's supervised stdio process as an MCP transport."""

    def __init__(
        self,
        backend: SupportsStdio,
        command: str,
        args: tuple[str | WorkspaceResourcePath, ...],
        resources: tuple[WorkspaceResource, ...],
        environment: "Mapping[str, str] | None" = None,
        *,
        cwd_resource_id: str | None = None,
    ) -> None:
        self._backend = backend
        self._command = command
        self._args = args
        self._resources = resources
        self._environment = dict(environment or {})
        self._cwd_resource_id = cwd_resource_id
        self._process: WorkspaceStdioProcess | None = None

    @asynccontextmanager
    async def connect_session(self, **session_kwargs: Any) -> AsyncIterator[ClientSession]:
        kwargs: dict[str, object] = {"resources": self._resources}
        if self._environment:
            kwargs["environment"] = self._environment
        if self._cwd_resource_id is not None:
            kwargs["cwd_resource_id"] = self._cwd_resource_id
        process = await self._backend.open_stdio_process(
            self._command,
            self._args,
            **kwargs,
        )
        self._process = process
        cleanup_started = False
        primary_error: BaseException | None = None
        try:
            read_send, read_receive = anyio.create_memory_object_stream(1)
            write_send, write_receive = anyio.create_memory_object_stream(1)
            async with read_send, read_receive, write_send, write_receive:
                client_session = ClientSession(
                    read_receive,
                    write_send,
                    **session_kwargs,
                )
                reader_scope = anyio.CancelScope()
                writer_scope = anyio.CancelScope()
                reader_done = anyio.Event()
                writer_done = anyio.Event()
                async with client_session:
                    async with anyio.create_task_group() as tasks:
                        tasks.start_soon(
                            self._read_worker,
                            process,
                            read_send,
                            reader_scope,
                            reader_done,
                        )
                        tasks.start_soon(
                            self._write_worker,
                            process,
                            write_receive,
                            writer_scope,
                            writer_done,
                        )
                        try:
                            yield client_session
                        finally:
                            cleanup_started = True
                            with anyio.CancelScope(shield=True):
                                await _close_process(
                                    process,
                                    reader_scope,
                                    writer_scope,
                                    reader_done,
                                    writer_done,
                                    read_send,
                                    read_receive,
                                    write_send,
                                    write_receive,
                                )
                                if self._process is process:
                                    self._process = None
        except BaseException as error:
            primary_error = _find_ai_error(error) or error
            if primary_error is error:
                raise
            raise primary_error from error
        finally:
            if not cleanup_started:
                # Session entry can fail before either bridge worker exists.
                # Its process still belongs to this transport until close succeeds.
                try:
                    with anyio.CancelScope(shield=True):
                        await self.close()
                except BaseException as cleanup_error:
                    if primary_error is not None and cleanup_error is not primary_error:
                        raise primary_error from cleanup_error
                    raise

    async def close(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            await process.close_stdin()
        finally:
            await process.close()
            if self._process is process:
                self._process = None

    @staticmethod
    async def _read_messages(
        process: WorkspaceStdioProcess,
        output: anyio.abc.ObjectSendStream[SessionMessage | Exception],
    ) -> None:
        pending = bytearray()
        async with output:
            try:
                while True:
                    chunk = await process.read_stdout(65536)
                    if not chunk:
                        if pending:
                            raise _invalid_protocol()
                        raise AIError(ErrorCode.SANDBOX_SESSION_LOST)
                    pending.extend(chunk)
                    while True:
                        separator = pending.find(b"\n")
                        if separator < 0:
                            break
                        frame = bytes(pending[:separator])
                        del pending[: separator + 1]
                        if not frame:
                            raise _invalid_protocol()
                        try:
                            message = _JSON_RPC_MESSAGE_ADAPTER.validate_json(frame)
                        except (TypeError, ValueError) as error:
                            raise _invalid_protocol() from error
                        await output.send(SessionMessage(message))
            except anyio.ClosedResourceError:
                return

    @classmethod
    async def _read_worker(
        cls,
        process: WorkspaceStdioProcess,
        output: anyio.abc.ObjectSendStream[SessionMessage | Exception],
        cancel_scope: anyio.CancelScope,
        done: anyio.Event,
    ) -> None:
        try:
            with cancel_scope:
                await cls._read_messages(process, output)
        finally:
            done.set()

    @staticmethod
    async def _write_messages(
        process: WorkspaceStdioProcess,
        incoming: anyio.abc.ObjectReceiveStream[SessionMessage],
    ) -> None:
        async with incoming:
            async for session_message in incoming:
                payload = session_message.message.model_dump_json(
                    by_alias=True,
                    exclude_none=True,
                )
                await process.write_stdin(payload.encode("utf-8") + b"\n")

    @classmethod
    async def _write_worker(
        cls,
        process: WorkspaceStdioProcess,
        incoming: anyio.abc.ObjectReceiveStream[SessionMessage],
        cancel_scope: anyio.CancelScope,
        done: anyio.Event,
    ) -> None:
        try:
            with cancel_scope:
                await cls._write_messages(process, incoming)
        finally:
            done.set()


def _invalid_protocol() -> AIError:
    return AIError(
        ErrorCode.CAPABILITY_RESOLUTION_INVALID,
        safe_details={"reason": "mcp_protocol_invalid"},
    )


async def _close_process(
    process: WorkspaceStdioProcess,
    reader_scope: anyio.CancelScope,
    writer_scope: anyio.CancelScope,
    reader_done: anyio.Event,
    writer_done: anyio.Event,
    read_send: anyio.abc.ObjectSendStream[SessionMessage | Exception],
    read_receive: anyio.abc.ObjectReceiveStream[SessionMessage | Exception],
    write_send: anyio.abc.ObjectSendStream[SessionMessage],
    write_receive: anyio.abc.ObjectReceiveStream[SessionMessage],
) -> None:
    await read_receive.aclose()
    await write_send.aclose()
    reader_scope.cancel()
    writer_scope.cancel()
    await reader_done.wait()
    await writer_done.wait()
    try:
        await process.close_stdin()
    finally:
        try:
            await process.close()
        finally:
            await read_send.aclose()
            await write_receive.aclose()


def _find_ai_error(error: BaseException) -> AIError | None:
    if isinstance(error, AIError):
        return error
    nested = getattr(error, "exceptions", None)
    if isinstance(nested, tuple):
        for value in nested:
            if isinstance(value, BaseException):
                result = _find_ai_error(value)
                if result is not None:
                    return result
    return None


__all__ = []
