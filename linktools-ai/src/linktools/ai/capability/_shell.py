#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Command tools borrowing the workspace provider's process ownership."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic_ai import Tool
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

from ..errors import AIError, ErrorCode
from ..workspace import SupportsCommandJobs, ToolPermissionPolicy, WorkspaceOperationRejected
from ._base import BaseCapability
from ._context import AgentContext
from ._services import ServiceKey
from ._tool_metadata import _registered_preview, tool_metadata
from ._tool_prompt import ToolUsage
from ._tool_signal import ToolCallRetry
from ._workspace_policy import workspace_policy_toolset

COMMAND_JOBS: ServiceKey[SupportsCommandJobs] = ServiceKey("command_jobs")

_ResultT = TypeVar("_ResultT")
_TOOL_NAMES = ("check_command", "run_command", "start_command", "stop_command")
_REJECTED_MESSAGES = {
    ErrorCode.REQUEST_FIELD_INVALID: "The command or command id is invalid. Use a valid command and retry.",
    ErrorCode.STORAGE_NOT_FOUND: (
        "command_id: The command id is unknown in this workspace. Copy an ID returned by start_command there."
    ),
    ErrorCode.AUTHORIZATION_DENIED: "The requested command is not allowed. Choose an allowed command and retry.",
    ErrorCode.TOOL_ARGUMENTS_TOO_LARGE: "The command arguments are too large. Use a smaller request and retry.",
    ErrorCode.TOO_MANY_PENDING_OPERATIONS: "Too many commands are pending. Check or stop an existing command first.",
}


class _ShellTools:
    def __init__(self, backend: SupportsCommandJobs | None) -> None:
        self.backend = backend

    def _require_backend(self, ctx: RunContext[AgentContext[object]]) -> SupportsCommandJobs:
        if self.backend is not None:
            return self.backend
        return BaseCapability.require_service(ctx, COMMAND_JOBS, code=ErrorCode.SANDBOX_UNAVAILABLE)

    async def _call(
        self, operation: Awaitable[_ResultT], *, name: str, rejected_codes: frozenset[ErrorCode],
    ) -> _ResultT:
        try:
            return await operation
        except AIError as error:
            if error.code not in rejected_codes or (
                name != "check_command" and not isinstance(error, WorkspaceOperationRejected)
            ):
                raise
            message = _REJECTED_MESSAGES[error.code]
            if error.code == ErrorCode.REQUEST_FIELD_INVALID and name in ("check_command", "stop_command"):
                message = (
                    "command_id: The command id is invalid or unknown in this workspace. "
                    "Copy an ID returned by start_command there."
                )
            raise ToolCallRetry(message) from error

    async def run_command(
        self,
        ctx: RunContext[AgentContext[object]],
        command: str,
        *,
        timeout_seconds: float | None = None,
    ) -> str:
        """Execute a shell command and return its output.

        Args:
            command: The shell command to run.
            timeout_seconds: Maximum seconds to wait (default: 30).

        Returns:
            Labeled stdout/stderr output with exit code on non-zero exit.
        """
        return await self._call(
            self._require_backend(ctx).run_command(
                command,
                timeout_seconds=timeout_seconds,
            ),
            name="run_command",
            rejected_codes=frozenset(
                {
                    ErrorCode.REQUEST_FIELD_INVALID,
                    ErrorCode.AUTHORIZATION_DENIED,
                    ErrorCode.TOOL_ARGUMENTS_TOO_LARGE,
                }
            ),
        )

    async def start_command(self, ctx: RunContext[AgentContext[object]], command: str) -> str:
        """Start a long-running command in the background (e.g. a server or watcher).

        Callers MUST call `stop_command(command_id)` when done to terminate the
        process and clean up temporary output files.

        Args:
            command: The shell command to run in the background.

        Returns:
            A message containing the unique command ID for later check/stop calls.
        """
        return await self._call(
            self._require_backend(ctx).start_command(command),
            name="start_command",
            rejected_codes=frozenset(
                {
                    ErrorCode.REQUEST_FIELD_INVALID,
                    ErrorCode.AUTHORIZATION_DENIED,
                    ErrorCode.TOOL_ARGUMENTS_TOO_LARGE,
                    ErrorCode.TOO_MANY_PENDING_OPERATIONS,
                }
            ),
        )

    async def check_command(self, ctx: RunContext[AgentContext[object]], command_id: str) -> str:
        """Check the status and recent output of a background command.

        Args:
            command_id: The ID returned by start_command.

        Returns:
            Status and recent output of the background command.
        """
        return await self._call(
            self._require_backend(ctx).check_command(command_id),
            name="check_command",
            rejected_codes=frozenset(
                {
                    ErrorCode.REQUEST_FIELD_INVALID,
                    ErrorCode.STORAGE_NOT_FOUND,
                    ErrorCode.AUTHORIZATION_DENIED,
                }
            ),
        )

    async def stop_command(self, ctx: RunContext[AgentContext[object]], command_id: str) -> str:
        """Stop a background command and return its final output.

        Args:
            command_id: The ID returned by start_command.

        Returns:
            Final output and exit status of the stopped command.
        """
        return await self._call(
            self._require_backend(ctx).stop_command(command_id),
            name="stop_command",
            rejected_codes=frozenset(
                {
                    ErrorCode.REQUEST_FIELD_INVALID,
                    ErrorCode.STORAGE_NOT_FOUND,
                    ErrorCode.AUTHORIZATION_DENIED,
                }
            ),
        )


class ShellCapability(BaseCapability[Any]):
    """Expose command tools; the supplied native workspace remains the sole owner."""

    id = "runtime.shell"

    def __init__(
        self, *, _assembled: bool = False, _toolset: AbstractToolset[Any] | None = None,
    ) -> None:
        self._assembled = _assembled
        self._toolset = _toolset

    def tool_definitions(self) -> tuple[Tool[Any], ...]:
        return _tools(None, _TOOL_NAMES)

    @classmethod
    def for_backend(
        cls, selected_tool_names: Sequence[str], *, backend: SupportsCommandJobs,
        policy: ToolPermissionPolicy | None = None,
    ) -> "ShellCapability":
        """Build a standalone capability borrowing the caller's backend."""
        if selected_tool_names and not isinstance(backend, SupportsCommandJobs):
            raise AIError(ErrorCode.SANDBOX_UNAVAILABLE,
                          safe_details={"reason": "workspace_command_jobs_required"})
        return cls(_assembled=True, _toolset=_shell_toolset(
            selected_tool_names, backend,
            lambda toolset: workspace_policy_toolset(toolset, policy or ToolPermissionPolicy()),
        ))

    def for_runtime(
        self, selected_tool_names: Sequence[str], *,
        wrap_toolset: Callable[[AbstractToolset[Any]], AbstractToolset[Any]],
    ) -> WrapperCapability[Any]:
        """Attach the runtime toolset without rebuilding the configured declaration."""
        return _RuntimeShell(wrapped=self, toolset=_shell_toolset(selected_tool_names, None, wrap_toolset))

    def get_toolset(self) -> AbstractToolset[Any] | None:
        if not self._assembled:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "phase": "shell_toolset", "reason": "worker_not_bound",
            })
        return self._toolset


@dataclass
class _RuntimeShell(WrapperCapability[Any]):
    wrapped: ShellCapability
    toolset: AbstractToolset[Any] | None = None

    def get_toolset(self) -> AbstractToolset[Any] | None:
        return self.toolset

    def get_tool_usage(self) -> ToolUsage | None:
        return self.wrapped.get_tool_usage()


def _shell_toolset(
    selected_tool_names: Sequence[str], backend: SupportsCommandJobs | None,
    wrap_toolset: Callable[[AbstractToolset[Any]], AbstractToolset[Any]],
) -> AbstractToolset[Any] | None:
    selected = frozenset(selected_tool_names)
    if selected.difference(_TOOL_NAMES):
        raise ValueError("unknown shell tools")
    if not selected:
        return None
    tools = _tools(backend, tuple(name for name in _TOOL_NAMES if name in selected), previews=True)
    return wrap_toolset(FunctionToolset(tools, id="shell"))


def _tools(backend: SupportsCommandJobs | None, names: Sequence[str], *, previews: bool = False) -> tuple[Tool[Any], ...]:
    surface = _ShellTools(backend)
    return tuple(Tool(
        getattr(surface, name), takes_ctx=True, name=name,
        metadata=tool_metadata(tool_class="shell", effect_policy="none" if name == "check_command" else "non_replay_safe",
                               plan_safe=name == "check_command",
                               base=_registered_preview("command")
                               if previews and name in ("run_command", "start_command") else None),
    ) for name in names)


__all__ = ["COMMAND_JOBS", "ShellCapability"]
