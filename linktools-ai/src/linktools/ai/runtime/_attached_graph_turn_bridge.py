#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wire attached Graph execution to canonical session turns."""

import secrets
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Literal

from ..core import AuthorizationAction, ExecutionStatus, Principal, ResourceKind, ResourceRef, agent_conversation_id
from ..errors import AIError, ErrorCode
from ..execution import CancelExecutionRequest
from ..persistence.commands import graph_deferred_wait, graph_task_repository

if TYPE_CHECKING:
    from sqlalchemy import RowMapping
    from ..core import AuthorizationPolicy, OperationLedgerRecord
    from ..execution import ExecutionHandle, ExecutionRecord, ExecutionRequest, ExecutionStartReservation
    from ..inputs import InputCaptures
    from ..persistence import Persistence
    from ..persistence.graph_turns import GraphDeferredWait
    from ..persistence.runs import RuntimeAgentRunStore
    from ..persistence.turns import SessionTurnKey, SqlSessionTurns
    from ..task import TaskGraphAdmission, TaskLease, TaskNodeInvocation
    from ._execution import DefaultExecutionService
    from ._local import LocalExecutionBackend
    from ._regenerable_turn import _RegenerableTurnRunner


class _AttachedGraphTurnBridge:
    def __init__(
        self, state: "Persistence", backend: "LocalExecutionBackend", execution: "DefaultExecutionService", *,
        turn_runner: "_RegenerableTurnRunner | None", authorization: "AuthorizationPolicy",
        enable_turn_sessions: bool, namespace: str, tenant_id: str,
        run_store: "RuntimeAgentRunStore", wake_graph: Callable[[str, str], Awaitable[None]] | None,
        input_captures: Callable[[], "InputCaptures"],
    ) -> None:
        self._state = state
        self._backend = backend
        self._execution = execution
        self._turn_runner = turn_runner
        self._authorization = authorization
        self._enable_turn_sessions = enable_turn_sessions
        self._namespace = namespace
        self._tenant_id = tenant_id
        self._run_store = run_store
        self._wake_graph = wake_graph
        self._input_captures = input_captures

    def bind_runner(self) -> None:
        self._execution._start_attached_graph = self.start_attached_graph
        self._turn_runner._cancel_graph_turn = self.cancel_graph_turn

    def bind_sessions(self) -> None:
        self._execution._canonical_graph_session = self.canonical_graph_session
        self._backend._resolve_graph_cancel_link = self.resolve_graph_cancel_link
        self._backend._has_graph_execution_link = self.has_graph_execution_link
        self._execution._is_linked_graph_turn = self.is_linked_graph_turn
        self._execution._settle_cold_graph_cancel = self.settle_cold_graph_cancel
        self._execution._recover_undispatched_graph_turn = self.recover_undispatched_graph_turn

    def bind_deferred(self) -> None:
        self._backend._queue_deferred_graph = self._execution._queue_deferred_graph = self.queue_deferred_graph
        if self._turn_runner is not None:
            self._execution._resume_bound_graph_turn = self.resume_bound_graph_turn

    async def start_attached_graph(
        self, request: "ExecutionRequest", reservation: "ExecutionStartReservation", session_id: str,
        session_row: Mapping[str, object], task_admission: "TaskGraphAdmission",
        task_invocation: "TaskNodeInvocation", dependency_hold_id: str | None,
    ) -> "ExecutionHandle":
        task_repository = graph_task_repository(self._state.task.tasks)
        if task_repository is None:
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        return await self._backend.graph_execution.start(
            request, reservation, session_id=session_id, session_row=session_row, runner=self._turn_runner,
            authorization=self._authorization, task_repository=task_repository,
            task_admission=task_admission, task_invocation=task_invocation,
            dependency_hold_id=dependency_hold_id, record_task_invocation=self._input_captures().record_invocation,
        )

    async def cancel_graph_turn(self, key: "SessionTurnKey", principal: Principal) -> bool:
        result = await self._execution.cancel(
            key.turn_id, CancelExecutionRequest(principal, secrets.token_hex(16)),
        )
        return result.cancelled

    async def canonical_graph_session(self, session_id: str, principal: Principal) -> "RowMapping | None":
        if not self._enable_turn_sessions:
            raise AIError(
                ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                safe_details={"reason": "turn_session_authorization_not_configured"},
            )
        await self._authorization.authorize(
            principal, AuthorizationAction.SESSION_READ,
            ResourceRef(ResourceKind.SESSION, session_id, self._tenant_id),
        )
        return await self._state.session_turns.get_session(session_id)

    async def resolve_graph_cancel_link(
        self, record: "ExecutionRecord", principal: Principal | None,
    ) -> "tuple[SqlSessionTurns, SessionTurnKey, int] | None":
        if not record.requires_task_invocation_capture or record.session_id is not None:
            return None
        linked = await self._state.session_turns.linked_graph_turn(record.execution_id)
        if linked is None:
            return None
        key, generation = linked
        if principal is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        await self._authorization.authorize(
            principal, AuthorizationAction.SESSION_READ,
            ResourceRef(ResourceKind.SESSION, key.session_id, self._tenant_id),
        )
        return self._state.session_turns, key, generation

    async def has_graph_execution_link(self, execution_id: str) -> bool:
        return await self._state.session_turns.linked_graph_turn(execution_id) is not None

    async def is_linked_graph_turn(self, record: "ExecutionRecord", principal: Principal) -> bool:
        return await self.resolve_graph_cancel_link(record, principal) is not None

    async def settle_cold_graph_cancel(
        self, record: "ExecutionRecord", node_id: str, operation: "OperationLedgerRecord", principal: Principal,
    ) -> bool:
        linked = await self.resolve_graph_cancel_link(record, principal)
        if linked is None:
            return False
        turns, key, generation = linked
        if record.status is ExecutionStatus.CANCELLED:
            return True
        if record.status is not ExecutionStatus.CANCELLING or self._backend.worker_installed(record.execution_id):
            return False
        turn = await turns.get_turn(key)
        if turn is None or turn["generation"] != generation or turn["state"] != "cancelling":
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        task_repository = graph_task_repository(self._state.task.tasks)
        if task_repository is None:
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        finished = await self._backend.graph_execution.settle_cold_cancel(
            record, turns=turns, key=key, generation=generation, turn_no=turn["turn_no"],
            task_repository=task_repository, node_id=node_id, operation=operation,
        )
        if finished.status is not ExecutionStatus.CANCELLED:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_turn_cancel", "reason": "terminal_cancellation_unconfirmed"},
            )
        if self._turn_runner is not None:
            self._turn_runner._gap(key)
            session_row = await turns.get_session(key.session_id)
            if session_row is not None:
                self._turn_runner._notice_lifecycle(key, "terminal", session_row["revision"])
        return True

    async def recover_undispatched_graph_turn(
        self, record: "ExecutionRecord", invocation: "TaskNodeInvocation",
        operation: "OperationLedgerRecord", principal: Principal,
    ) -> bool:
        linked = await self.resolve_graph_cancel_link(record, principal)
        if linked is None:
            return False
        if self._turn_runner is None:
            raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, safe_details={
                "phase": "graph_turn_task_cancel", "reason": "session_turn_runner_missing",
            })
        task_repository = graph_task_repository(self._state.task.tasks)
        if task_repository is None:
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        handle = await self._backend.graph_execution.recover_undispatched(
            record, runner=self._turn_runner, authorization=self._authorization, task_repository=task_repository,
            task_invocation=invocation, recovery_operation=operation,
            record_task_invocation=self._input_captures().record_invocation,
        )
        if handle is None or handle.execution_id != record.execution_id:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_turn_recovery", "reason": "resumed_execution_not_confirmed"},
            )
        return True

    def _graph_wait_proof(
        self, record: "ExecutionRecord", turns: "SqlSessionTurns", key: "SessionTurnKey",
        generation: int, turn: "RowMapping", lease: "TaskLease | None",
    ) -> "GraphDeferredWait":
        from ._regenerable_turn import _TURN_BYTES

        return graph_deferred_wait(
            turns, key, generation,
            step_store=self._run_store.step_store, task_repository=self._state.task.tasks, task_lease=lease,
            step_conversation_id=agent_conversation_id(
                namespace=self._namespace, tenant_id=self._tenant_id, execution_id=record.execution_id,
            ),
            checkpoint_id=turn["result_json"]["checkpoint_id"], max_bytes=_TURN_BYTES,
        )

    async def queue_deferred_graph(self, record: "ExecutionRecord") -> bool:
        if not record.requires_task_invocation_capture or record.session_id is not None:
            return False
        turns = self._state.session_turns
        link = await turns.linked_graph_turn(record.execution_id)
        if link is None:
            return False
        key, generation = link
        turn = await turns.get_turn(key)
        if turn is None or turn["generation"] != generation:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if turn["state"] not in {"waiting", "ready"}:
            return True
        principal = Principal(record.principal_id, self._tenant_id, record.principal_kind)
        captured = await self._input_captures().read_invocation_node(record.execution_id, principal=principal)
        if captured is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_turn_recovery", "reason": "task_invocation_capture_missing"},
            )
        graph_id, node = captured
        if turn["state"] == "ready":
            if self._wake_graph is not None:
                await self._wake_graph(graph_id, self._tenant_id)
            return True
        proof = self._graph_wait_proof(record, turns, key, generation, turn, None)
        queued = await self._backend.queue_parked_graph_turn(record, graph=proof, graph_id=graph_id, node_id=node.node_id)
        if queued and self._wake_graph is not None:
            await self._wake_graph(graph_id, self._tenant_id)
        return True

    async def resume_bound_graph_turn(
        self, record: "ExecutionRecord", invocation: "TaskNodeInvocation",
    ) -> Literal["waiting", "resumed"] | None:
        if record.status is not ExecutionStatus.WAITING_DEFERRED:
            return None
        linked = await self.resolve_graph_cancel_link(record, invocation.principal)
        if linked is None:
            return None
        turns, key, generation = linked
        turn = await turns.get_turn(key)
        if turn is None or turn["generation"] != generation:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_turn_resume", "reason": "turn_generation_missing_or_mismatched"},
            )
        if turn["state"] == "waiting":
            return "waiting"
        if turn["state"] != "ready":
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_turn_resume", "reason": "turn_not_ready_to_resume"},
            )
        if invocation.task_lease is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        proof = self._graph_wait_proof(record, turns, key, generation, turn, invocation.task_lease)
        handle = await self._backend.graph_execution.resume_ready(
            record, runner=self._turn_runner, authorization=self._authorization, graph=proof,
            task_invocation=invocation, recovery_operation=None,
        )
        if handle is None or handle.execution_id != record.execution_id:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_turn_resume", "reason": "resumed_execution_not_confirmed"},
            )
        return "resumed"
