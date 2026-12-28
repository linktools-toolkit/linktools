#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-owned turn and attempt identity records."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from pydantic_ai.messages import ModelMessage
from ..core import Principal
from ..storage import (
    TurnCoordination,
    TurnScope,
)
from ..steps import NativeLifecycleEvent
from ..session import SessionRecord, SessionTurnRef
from ..execution import (
    ExecutionRecord,
    ExecutionHandle,
    ExecutionStartReservation,
)
from ..persistence.state import Observed
from ..persistence import SqlStepStore

if TYPE_CHECKING:
    from ..persistence.turns import SessionTurnKey, SqlSessionTurns
    from ..persistence import NativeMessageRoot
    from ..persistence.contracts import TaskRepository
    from ..task import TaskLease
    from ._regenerable_turn import _AttachedGraphTurn
    from ._native_subagent import NativeSubagentAdmission


@dataclass(frozen=True, slots=True)
class _InitialAttemptCapture:
    execution: ExecutionRecord
    session: SessionRecord | None = None

@dataclass(slots=True, kw_only=True)
class _ChildWorkerScope:
    stopping: bool = False
    children: dict[str, "_OwnedExecutionTurn"] = field(default_factory=dict)
    delegated_children: set[str] = field(default_factory=set)
    admissions: set[asyncio.Future[None]] = field(default_factory=set)

@dataclass(slots=True)
class _OwnedNativeParent(_ChildWorkerScope):
    key: "SessionTurnKey"
    generation: int
    principal: Principal
    stop_children: Callable[[], Awaitable[frozenset[str] | None]]
    child_stop: asyncio.Task[frozenset[str] | None] | None = None
    child_approvals: dict[str, "NativeSubagentAdmission"] = field(default_factory=dict)
    parked_cancels: dict[str, tuple[int, int]] = field(default_factory=dict)

@dataclass(slots=True)
class _OwnedExecutionTurn(_ChildWorkerScope):
    reservation: ExecutionStartReservation
    coordination: TurnCoordination | None
    principal: Principal
    scope: TurnScope | None = None
    native_parent: "NativeSubagentAdmission | None" = None
    admitting: bool = True
    notice_admitted: bool = False
    notice_recovery_terminal: bool = False
    producer_generation: int | None = None
    attempt: _InitialAttemptCapture | None = None
    boundary: asyncio.Lock = field(default_factory=asyncio.Lock)
    observed: Observed[ExecutionRecord] | None = None
    session_turn: SessionTurnRef | None = None
    tool_admission: Callable[..., Awaitable[object]] | None = None
    tool_terminal: Callable[..., Awaitable[object]] | None = None
    tool_unknown: Callable[..., Awaitable[object]] | None = None
    cancel_requested: bool = False
    lifetime: asyncio.Task[object] | None = None
    closed: asyncio.Event = field(default_factory=asyncio.Event)
    admission: asyncio.Future[ExecutionHandle] | None = None
    graph_turn: "_AttachedGraphTurn | None" = None
    graph_turns: "SqlSessionTurns | None" = None
    graph_terminal_notice: Callable[..., None] | None = None
    graph_step_checkpoint: tuple[SqlStepStore, str, str, str, int] | None = None
    graph_step_terminal_marker: "tuple[SqlStepStore, NativeLifecycleEvent] | None" = None
    graph_step_alias: "tuple[str, NativeMessageRoot, Sequence[ModelMessage]] | None" = None
    graph_producer_stopped: "Callable[[_AttachedGraphTurn], None] | None" = None
    graph_terminal_confirmed: bool = False
    graph_wait_owner: "tuple[TaskRepository, TaskLease] | None" = None
    graph_interrupted_step: tuple[SqlStepStore, str, str, str] | None = None
    graph_wait_confirmed: bool = False
