#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task-node runner contracts shared by TaskGraph schedulers and Runtime adapters."""

import re
from datetime import datetime
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Generic, Literal, Protocol, TypeVar, runtime_checkable

from ..core import CorrelationData, ExecutionStatus, JsonValue, OperationLedgerRecord, Principal
from ..errors import AIError, ErrorCode, durable_error_details
from ._capture import TaskInvocationInputRef
from ._graph import TaskDependencyResult, TaskLease, TaskNode
from ._handler import TaskDependencyState, TaskEffectResolution

AppT = TypeVar("AppT")


@dataclass(frozen=True, slots=True)
class TaskNodeRunResult:
    result_digest: str
    execution_id: "str | None" = None
    expanded_nodes: "tuple[TaskNode, ...]" = ()
    deferred: bool = False
    retry_at: "datetime | None" = None

    def __post_init__(self) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", self.result_digest) is None:
            raise ValueError("task node result digest is invalid")
        if self.execution_id is not None and (
            not isinstance(self.execution_id, str) or not self.execution_id.strip()
        ):
            raise ValueError("task node result execution id is invalid")
        expanded_nodes = tuple(self.expanded_nodes)
        if any(not isinstance(node, TaskNode) for node in expanded_nodes):
            raise TypeError("expanded task nodes are invalid")
        if self.retry_at is not None and self.retry_at.tzinfo is None:
            raise ValueError("task retry timestamp must be timezone-aware")
        if self.deferred and self.retry_at is not None:
            raise ValueError("deferred task cannot also request retry")
        object.__setattr__(self, "expanded_nodes", expanded_nodes)


class TaskNodeRunError(AIError):
    """A task-node failure tied to one concrete execution."""

    def __init__(
        self,
        code: ErrorCode,
        execution_id: str,
        *,
        safe_details: "Mapping[str, JsonValue] | None" = None,
        error_origin: Literal["node", "execution"] = "execution",
        terminal_status: "ExecutionStatus | None" = None,
    ) -> None:
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("task node failure execution id is required")
        if error_origin not in {"node", "execution"}:
            raise ValueError("task node failure origin is invalid")
        if terminal_status is not None and (
            not isinstance(terminal_status, ExecutionStatus)
            or terminal_status not in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}
        ):
            raise ValueError("task node failure terminal status is invalid")
        if terminal_status is not None:
            safe_details = durable_error_details(
                code, phase="graph_execution_result", safe_details=safe_details,
            )
        super().__init__(code, safe_details=safe_details)
        self.execution_id = execution_id
        self.error_origin = error_origin
        # Evidence from a confirmed execution result, never inferred from its error code.
        self.terminal_status = terminal_status


@runtime_checkable
class TaskNodeRunControl(Protocol):
    @property
    def execution_id(self) -> "str | None": ...

    async def bind_execution(self, execution_id: str) -> None: ...

    async def handoff_execution(
        self,
        execution_id: str,
        *,
        occupies_concurrency: bool = True,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class TaskNodeInvocation:
    node: TaskNode
    graph_id: str
    principal: Principal
    correlation: CorrelationData
    dependency_results: "Mapping[str, TaskDependencyResult]"
    execution_id: "str | None" = None
    dependency_states: "Mapping[str, TaskDependencyState]" = field(default_factory=dict)
    task_lease: "TaskLease | None" = None
    input_capture: "TaskInvocationInputRef | None" = None
    cancel_authority: tuple[OperationLedgerRecord, Principal] | None = None


class TaskNodeRunner(Protocol, Generic[AppT]):
    async def run(
        self,
        invocation: TaskNodeInvocation,
        *,
        control: TaskNodeRunControl,
    ) -> TaskNodeRunResult: ...

    async def wait_bound(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
    ) -> TaskNodeRunResult: ...

    async def inspect_bound(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
    ) -> "TaskNodeRunResult | None": ...

    async def supply_input(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
        value: JsonValue,
    ) -> TaskNodeRunResult: ...

    async def resolve_effect(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
        resolution: TaskEffectResolution,
    ) -> "TaskNodeRunResult | None": ...

    async def cancel(self, invocation: TaskNodeInvocation) -> None:
        """Cancel one invocation; repeated calls for the same execution are safe."""


__all__ = [
    "TaskNodeInvocation",
    "TaskNodeRunControl",
    "TaskNodeRunError",
    "TaskNodeRunResult",
    "TaskNodeRunner",
]
