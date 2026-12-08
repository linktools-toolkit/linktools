#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trace declarations and per-run publication handles."""

from __future__ import annotations

from copy import copy
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar, cast

from pydantic_ai.capabilities import (
    AbstractCapability,
    CapabilityOrdering,
)
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import RunContext as PydanticRunContext
from pydantic_ai.tools import ToolDefinition

from ..core import CommitPolicy, DEFAULT_TRACE_BATCH_SIZE, DEFAULT_TRACE_FLUSH_INTERVAL
from ..errors import AIError, ErrorCode
from ._base import BaseCapability
from ._context import AgentContext
from ._services import ServiceKey


AppT = TypeVar("AppT")


@dataclass(frozen=True, slots=True)
class TraceRun(Generic[AppT]):
    """The publication handle for one admitted Trace run."""

    commit: CommitPolicy
    _service: AbstractCapability[AgentContext[AppT]] = field(repr=False)
    _flush: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)
    _declaration_type: type[TraceCapability[Any]] = field(
        default_factory=lambda: TraceCapability, kw_only=True, repr=False, compare=False,
    )

    async def flush(self) -> None:
        """Publish this run's captured Trace frontier to its source archive.

        Success is a source-confirmed visibility barrier, not buffer admission.
        Future observations keep the configured batching policy. This does not
        capture hooks that have not run, commit business state, or drain other runs.
        """
        if self._flush is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "phase": "checkpoint_persistence", "reason": "checkpoint_flush_not_bound",
            })
        await self._flush()


TRACE_RUNS: ServiceKey[Mapping[str | int, TraceRun[object]]] = ServiceKey("trace_runs")


class TraceCapability(BaseCapability[AgentContext[AppT]]):
    """Retain model, transcript and tool evidence without enabling recovery.

    Runtime supplies defaults for omitted batch timing. A standalone declaration
    uses the built-in Trace defaults.
    A borrowed write buffer supports optional batch publication. Without one,
    batch observation boundaries await publication. Terminal mode retains observations
    until Runtime seals the final tail or a required safety boundary publishes them.

    Physical routes and caches belong to PersistenceStorage. Trace routes must
    share the execution StateStorageGroup. Storage caches do not supply the
    independent ``commit.buffer`` policy.
    """

    id = "runtime.trace"

    def __init__(
        self, *,
        commit: CommitPolicy = CommitPolicy.batch(),
        record_http_bodies: bool = False,
    ) -> None:
        if not isinstance(record_http_bodies, bool):
            raise TypeError("record_http_bodies must be bool")
        self._record_http_bodies = record_http_bodies
        if not isinstance(commit, CommitPolicy) or commit.mode not in {"sync", "batch", "terminal"}:
            raise ValueError("Trace requires sync, batch or terminal commit")
        self._declared_commit = commit
        self._commit = commit.resolve_batch(
            batch_size=DEFAULT_TRACE_BATCH_SIZE, flush_interval=DEFAULT_TRACE_FLUSH_INTERVAL,
        )

    @property
    def record_http_bodies(self) -> bool:
        """Whether the declaration opts into retaining supported HTTP wire bodies."""
        return self._record_http_bodies

    @property
    def commit(self) -> CommitPolicy:
        return self._commit

    def with_commit_defaults(self, *, batch_size: int, flush_interval: float) -> TraceCapability[AppT]:
        """Resolve omitted timing without modifying the reusable declaration."""
        commit = self._declared_commit.resolve_batch(batch_size=batch_size, flush_interval=flush_interval)
        if commit == self._commit:
            return self
        resolved = copy(self)
        resolved._commit = commit
        return resolved

    @classmethod
    def for_context(
        cls, ctx: AgentContext[AppT] | PydanticRunContext[AgentContext[AppT]],
    ) -> TraceRun[AppT]:
        """Resolve the active run handle for this Trace declaration."""
        if isinstance(ctx, AgentContext):
            if ctx.tool_call is None or cls.id is None:
                raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING)
            return cls._require_run(ctx, cls.id, missing=ErrorCode.CAPABILITY_REQUIRED_MISSING)
        capability = ctx.capabilities.get(cls.id)
        if isinstance(capability, cls):
            return capability._run(ctx)
        if cls.id is None:
            raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING)
        return cls._require_run(ctx.deps, cls.id, missing=ErrorCode.CAPABILITY_REQUIRED_MISSING)

    def _run(self, ctx: PydanticRunContext[AgentContext[AppT]]) -> TraceRun[AppT]:
        key = self.id if self.id is not None else id(self)
        return self._require_run(ctx.deps, key)

    @classmethod
    def _require_run(
        cls, deps: AgentContext[AppT], key: str | int, *,
        missing: ErrorCode = ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
    ) -> TraceRun[AppT]:
        runs = deps.services.get(TRACE_RUNS)
        trace = runs.get(key) if runs is not None else None
        if trace is None:
            raise AIError(missing, safe_details={
                "phase": "checkpoint_persistence", "reason": "checkpoint_service_not_bound",
            })
        if not issubclass(trace._declaration_type, cls):
            raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING)
        return cast(TraceRun[AppT], trace)

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost")

    async def before_run(self, ctx: PydanticRunContext[AgentContext[AppT]]) -> None:
        return await self._run(ctx)._service.before_run(ctx)

    async def after_run(
        self,
        ctx: PydanticRunContext[AgentContext[AppT]],
        *,
        result: AgentRunResult[Any],
    ) -> AgentRunResult[Any]:
        return await self._run(ctx)._service.after_run(ctx, result=result)

    async def on_run_error(
        self, ctx: PydanticRunContext[AgentContext[AppT]], *, error: BaseException
    ) -> AgentRunResult[Any]:
        return await self._run(ctx)._service.on_run_error(ctx, error=error)

    async def before_tool_execute(
        self,
        ctx: PydanticRunContext[AgentContext[AppT]],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        return await self._run(ctx)._service.before_tool_execute(
            ctx, call=call, tool_def=tool_def, args=args
        )

    async def after_tool_execute(
        self,
        ctx: PydanticRunContext[AgentContext[AppT]],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        return await self._run(ctx)._service.after_tool_execute(
            ctx, call=call, tool_def=tool_def, args=args, result=result
        )

    async def on_tool_execute_error(
        self,
        ctx: PydanticRunContext[AgentContext[AppT]],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        error: Exception,
    ) -> Any:
        return await self._run(ctx)._service.on_tool_execute_error(
            ctx, call=call, tool_def=tool_def, args=args, error=error
        )


__all__ = ["TRACE_RUNS", "TraceCapability", "TraceRun"]
