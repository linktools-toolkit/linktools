#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable deferred execution state commands."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Protocol
from uuid import uuid4
from ..core import (
    ApprovalStatus,
    ExecutionEventType,
    ExecutionStatus,
    ExternalCallStatus,
    OperationLedgerInput,
    ToolOperationStatus,
    canonical_json_bytes,
    agent_run_id,
)
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from ..model.messages import encode_model_messages
from .contracts import (
    deferred_resource_id,
    ApprovalRecord,
    EventRepository,
    ExecutionCancelRequestCommit,
    ExecutionEventAppend,
    ExecutionRecord,
    ExecutionRepository,
    ExternalCallRecord,
    PendingToolContinuation,
    OperationLedgerRepository,
    CheckpointRepositories,
    ExecutionRecoveryState,
    RecoveryHandoffPhase,
    ToolOperationRecord,
)
from .durability import (
    CommitObservation,
    DurableCommitResult,
    DurableCommitState,
    run_durable_commit,
)
from .graph_turns import GraphDeferredWait as _GraphDeferredWait
from ._execution_repository import ExecutionRepositoryImpl
from .turns import SourceTurnWriteFence
from ._checkpoint_repositories import ToolRepositoryImpl
from ._repository_common import (
    dedupe_stores as _dedupe_stores,
    operation_identity_matches,
    partial_runtime_commit as _partial_integrity,
    read_execution,
    same_group as _same_group,
    validate_recovery_operation,
)
from ._graph_turn_authority import GraphTurnAuthority
from .state import (
    StateGroupTransaction,
    StateStore,
    StateTransaction,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._session_turn_sql import SessionTurnKey, SqlSessionTurns


class _NativeChildResume(Protocol):
    async def guard_deferred_resume(
        self, child_store: StateStore, write: Callable[[StateTransaction], Awaitable[ExecutionRecord]],
    ) -> ExecutionRecord: ...

    def require_deferred_child(self, child: ExecutionRecord) -> None: ...


class DeferredStateCommands:
    """Own durable deferred admission, waiting publication, cancellation and resume."""

    def __init__(
        self, execution: ExecutionRepository, *, namespace: str,
        checkpoint: CheckpointRepositories | None, events: EventRepository,
        operations: OperationLedgerRepository | None, tools: object | None,
        background_tasks: "set[asyncio.Task[object]]", graph_authority: GraphTurnAuthority,
    ) -> None:
        self._execution = execution
        self._namespace = namespace
        self._tenant_id = execution.tenant_id
        self._checkpoint = checkpoint
        self._events = events
        self._operations = operations
        self._tools = tools
        self._background_tasks = background_tasks
        self.graph_authority = graph_authority

    async def commit_deferred_checkpoint(
        self,
        *,
        execution_id: str,
        tenant_id: str,
        expected_execution_revision: int,
        expected_event_seq: int,
        expected_agent_run_seq: int,
        continuation: PendingToolContinuation,
        audit_events: Sequence[ExecutionEventAppend] = (),
        approval_records: Sequence[ApprovalRecord] = (),
        external_records: Sequence[ExternalCallRecord] = (),
        occurred_at: datetime,
        background_tasks: "set[asyncio.Task[object]] | None" = None,
        producer_generation: int | None = None,
        turn_fence: SourceTurnWriteFence | None = None,
        _graph_wait: _GraphDeferredWait | None = None,
    ) -> ExecutionRecord:
        if self._checkpoint is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        approvals = self._checkpoint.approvals
        external_calls = self._checkpoint.external_calls
        if occurred_at.tzinfo is None:
            raise ValueError("deferred checkpoint timestamp must be timezone-aware")
        if continuation.source_agent_run_id == "":
            raise ValueError("deferred checkpoint source step is required")
        approval_values = tuple(approval_records)
        external_values = tuple(external_records)
        request_events = tuple(
            ExecutionEventAppend(
                ExecutionEventType.APPROVAL_REQUESTED,
                {
                    "tool_call_id": item.tool_call_id,
                    "tool_name": item.tool_name,
                    "arguments_digest": item.arguments_payload.digest,
                },
            )
            for item in continuation.approvals
        ) + tuple(
            ExecutionEventAppend(
                ExecutionEventType.EXTERNAL_REQUESTED,
                {
                    "tool_call_id": item.tool_call_id,
                    "tool_name": item.tool_name,
                    "arguments_digest": item.arguments_payload.digest,
                },
            )
            for item in continuation.calls
        )
        if not request_events:
            raise ValueError("deferred checkpoint requires requests")
        if len(approval_values) != len(continuation.approvals):
            raise ValueError("approval records do not match continuation")
        if len(external_values) != len(continuation.calls):
            raise ValueError("external records do not match continuation")
        if any(
            record.execution_id != execution_id
            or self._tenant_id != tenant_id
            or record.status is not ApprovalStatus.PENDING
            for record in approval_values
        ):
            raise ValueError("approval record identity is invalid")
        if any(
            record.execution_id != execution_id
            or self._tenant_id != tenant_id
            or record.status is not ExternalCallStatus.PENDING
            for record in external_values
        ):
            raise ValueError("external record identity is invalid")
        if tuple(record.approval_id for record in approval_values) != tuple(
            deferred_resource_id(
                "approval-v1",
                tenant_id,
                execution_id,
                continuation.source_agent_run_id,
                item.tool_call_id,
            )
            for item in continuation.approvals
        ):
            raise ValueError("approval record ids do not match continuation")
        if tuple(record.call_id for record in external_values) != tuple(
            deferred_resource_id(
                "external-call-v1",
                tenant_id,
                execution_id,
                continuation.source_agent_run_id,
                item.tool_call_id,
            )
            for item in continuation.calls
        ):
            raise ValueError("external record ids do not match continuation")
        graph_stores = ()
        if _graph_wait is not None:
            from sqlalchemy import select
            from ._session_turn_sql import CanonicalDeferredFrontier
            from ._step_store import SqlStepStore

            graph = _graph_wait
            if (turn_fence is not None or _graph_wait.key.turn_id != execution_id
                    or producer_generation is None or producer_generation < 1
                    or type(graph.step_store) is not SqlStepStore or not graph.checkpoint_id
                    or graph.task_lease is None):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            graph.turns._require_checkpoint_store(graph.step_store)
            launch = (graph.turns, graph.key, graph.generation, graph.task_repository, graph.task_lease)
            graph_stores = self.graph_authority.launch_stores(execution_id, launch)
            turn_store, predicate, occupied = self.graph_authority.turn_owner(graph.turns, graph.key, graph.generation)
            row = graph.turns._turns
            frontier = CanonicalDeferredFrontier.from_json(graph.key, graph.generation, {
                "checkpoint_id": graph.checkpoint_id,
                "approval_operation_ids": [item.operation_id for item in continuation.approvals],
                "external_operation_ids": [item.operation_id for item in continuation.calls],
                "operation_metadata": {
                    item.operation_id: dict(item.metadata) for item in (*continuation.approvals, *continuation.calls)
                },
            }).to_json()
            if len(canonical_json_bytes(frontier)) > graph.max_bytes:
                raise AIError(ErrorCode.CONTEXT_PAYLOAD_TOO_LARGE)
            state_query = select(row.c.state, row.c.result_json, row.c.lease_until, occupied).where(*predicate)

            async def read_graph(group: StateGroupTransaction):
                async def read(session):
                    return (await session.execute(state_query)).one_or_none()
                return await group.transaction(turn_store).run_sql(graph.turns._context, read)

        stores = _dedupe_stores(
            (
                self._execution.state_store,
                *((turn_fence.store,) if turn_fence is not None else ()),
                *graph_stores,
                approvals.state_store,
                external_calls.state_store,
            )
        )
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

        async def operation() -> ExecutionRecord:
            async def mutate(
                group: StateGroupTransaction,
            ) -> ExecutionRecord:
                if turn_fence is not None:
                    await turn_fence.guard(execution_id)
                execution_tx = group.transaction(self._execution.state_store)
                recovery_tx = group.transaction(approvals.state_store)
                if producer_generation is not None:
                    await self._execution.require_execution_producer_in_transaction(
                        execution_tx, execution_id,
                        expected_producer_generation=producer_generation, allow_cancelling=False,
                    )
                current_execution = await self._execution.get_in_transaction(
                    execution_tx, execution_id, tenant_id=tenant_id,
                )
                current_checkpoint = current_execution
                if (
                    current_execution is None
                    or current_checkpoint is None
                    or current_checkpoint.recovery is None
                    or current_execution.status is not ExecutionStatus.STARTED
                    or current_execution.revision != expected_execution_revision
                    or current_execution.event_seq != expected_event_seq
                    or current_execution.agent_run_seq
                    != expected_agent_run_seq
                    or current_checkpoint.recovery_state is not ExecutionRecoveryState.ACTIVE
                    or current_checkpoint.recovery.agent_run_id
                    != continuation.source_agent_run_id
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                if _graph_wait is not None:
                    if (current_execution.root_execution_id != execution_id
                            or current_execution.session_id is not None
                            or current_execution.parent_execution_id is not None
                            or current_execution.parent_invocation_id is not None
                            or not current_execution.requires_task_invocation_capture
                            or not current_execution.restart_checkpoints
                            or current_execution.native_step_source is None
                            or current_execution.native_step_source != graph.step_store.backup_source
                            or expected_agent_run_seq < 1
                            or continuation.source_agent_run_id != agent_run_id(
                                namespace=self._namespace, tenant_id=self._tenant_id, execution_id=execution_id,
                                agent_run_seq=expected_agent_run_seq,
                            )):
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                for record in approval_values:
                    await approvals.create_in_transaction(recovery_tx, record)
                for record in external_values:
                    await external_calls.create_in_transaction(recovery_tx, record)
                updated_execution = (
                    await self._execution.enter_deferred_wait_in_transaction(
                        execution_tx,
                        execution_id,
                        tenant_id=tenant_id,
                        expected_revision=expected_execution_revision,
                        expected_event_seq=expected_event_seq,
                        expected_agent_run_seq=expected_agent_run_seq,
                        audit_events=audit_events,
                        deferred_events=request_events,
                        occurred_at=occurred_at,
                        recovery=replace(current_checkpoint.recovery, pending_tools=continuation),
                    )
                )
                if _graph_wait is not None:
                    async def park(session):
                        snapshot = await graph.step_store._capture_turn_checkpoint_row(
                            session, run_id=continuation.source_agent_run_id,
                            conversation_id=graph.step_conversation_id, replay_key=graph.checkpoint_id,
                        )
                        if snapshot is None or snapshot[0]["state"] != "interrupted" or not snapshot[1].count:
                            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                        changed = await session.execute(row.update().where(
                            *predicate, occupied, row.c.state == "accepted", row.c.lease_until > graph.turns._now,
                        ).values(state="waiting", lease_until=None, result_json=frontier))
                        if changed.rowcount != 1:
                            raise AIError(ErrorCode.STORAGE_CONFLICT)

                    await group.transaction(turn_store).run_sql(graph.turns._context, park)
                    await graph.task_repository._guard_bound_execution_in_transaction(
                        group.transaction(graph.task_repository.state_store), graph.task_lease, execution_id=execution_id,
                    )
                return updated_execution

            return await stores[0].storage_group.mutate(stores, mutate)

        async def readback() -> CommitObservation[ExecutionRecord]:
            async def read(group: StateGroupTransaction) -> CommitObservation[ExecutionRecord]:
                execution = await self._execution.get_in_transaction(
                    group.transaction(self._execution.state_store),
                    execution_id, tenant_id=tenant_id,
                )
                if execution is None or execution.recovery is None:
                    return _partial_integrity()
                if producer_generation is not None:
                    if execution.producer_generation != producer_generation:
                        return CommitObservation(
                            DurableCommitState.NOT_COMMITTED, error=AIError(ErrorCode.STORAGE_CONFLICT),
                        )
                    if execution.status is ExecutionStatus.CANCELLING:
                        return CommitObservation(
                            DurableCommitState.NOT_COMMITTED, error=AIError(ErrorCode.EXECUTION_CANCELLED),
                        )
                complete_members = True
                for expected in approval_values:
                    actual = await approvals.get_in_transaction(
                        group.transaction(approvals.state_store),
                        expected.approval_id, tenant_id=tenant_id,
                    )
                    if actual is not None and (
                        actual.approval_id != expected.approval_id
                        or actual.execution_id != execution_id
                    ):
                        return _partial_integrity()
                    complete_members = complete_members and actual is not None and (
                        actual.created_at == expected.created_at
                        and (actual.status is not ApprovalStatus.PENDING or actual == expected)
                    )
                for expected in external_values:
                    actual = await external_calls.get_in_transaction(
                        group.transaction(external_calls.state_store),
                        expected.call_id, tenant_id=tenant_id,
                    )
                    if actual is not None and (
                        actual.call_id != expected.call_id
                        or actual.execution_id != execution_id
                    ):
                        return _partial_integrity()
                    complete_members = complete_members and actual is not None and (
                        actual.created_at == expected.created_at
                        and (actual.status is not ExternalCallStatus.PENDING or actual == expected)
                    )
                if (
                    execution.status is ExecutionStatus.STARTED
                    and execution.revision == expected_execution_revision
                    and execution.event_seq == expected_event_seq
                    and execution.agent_run_seq == expected_agent_run_seq
                    and execution.recovery_state is ExecutionRecoveryState.ACTIVE
                    and execution.recovery.agent_run_id == continuation.source_agent_run_id
                ):
                    # Other owners may resolve or pre-create members. This command
                    # atomically publishes its members and execution frontier.
                    if _graph_wait is not None:
                        previous = await read_graph(group)
                        if previous is None or previous[0] != "accepted" or not previous[3]:
                            return _partial_integrity()
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if (
                    execution.status is ExecutionStatus.WAITING_DEFERRED
                    and execution.agent_run_seq == expected_agent_run_seq
                    and execution.recovery_state is ExecutionRecoveryState.WAITING
                    and execution.recovery.pending_tools == continuation
                ):
                    if not complete_members:
                        return _partial_integrity()
                    if _graph_wait is not None:
                        parked = await read_graph(group)
                        if parked is None or tuple(parked) != ("waiting", frontier, None, True):
                            return _partial_integrity()
                    return CommitObservation(DurableCommitState.COMMITTED, value=execution)
                return CommitObservation(DurableCommitState.UNRESOLVED)

            return await stores[0].storage_group.read_many(stores, read)

        owner_tasks = self._background_tasks if background_tasks is None else background_tasks
        outcome = await run_durable_commit(
            operation,
            readback,
            background_tasks=owner_tasks,
        )
        return _require_durable_record(outcome)

    async def commit_deferred_cancel_checkpoint(
        self,
        commit: ExecutionCancelRequestCommit,
        *,
        expected_pending_tools: PendingToolContinuation,
        background_tasks: "set[asyncio.Task[object]] | None" = None,
        _graph_wait: "tuple[SqlSessionTurns, SessionTurnKey, int, str] | None" = None,
    ) -> ExecutionRecord:
        if self._checkpoint is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        approvals = self._checkpoint.approvals
        external_calls = self._checkpoint.external_calls
        graph_store = None
        if _graph_wait is not None:
            from sqlalchemy import select
            from ._session_turn_sql import CanonicalDeferredFrontier

            turns, key, generation, checkpoint_id = _graph_wait
            if key.turn_id != commit.execution_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            graph_store, predicate, occupied = self.graph_authority.turn_owner(turns, key, generation)
            frontier = CanonicalDeferredFrontier.from_json(key, generation, {
                "checkpoint_id": checkpoint_id,
                "approval_operation_ids": [item.operation_id for item in expected_pending_tools.approvals],
                "external_operation_ids": [item.operation_id for item in expected_pending_tools.calls],
                "operation_metadata": {
                    item.operation_id: dict(item.metadata)
                    for item in (*expected_pending_tools.approvals, *expected_pending_tools.calls)
                },
            }).to_json()
            row = turns._turns
            graph_statement = select(row.c.state, row.c.result_json, row.c.lease_until, occupied).where(*predicate)

            async def graph_state(group: StateGroupTransaction):
                async def read(session):
                    return (await session.execute(graph_statement)).one_or_none()

                return await group.transaction(graph_store).run_sql(turns._context, read)

        stores = _dedupe_stores(
            (
                self._execution.state_store,
                *((graph_store,) if graph_store is not None else ()),
                approvals.state_store,
                external_calls.state_store,
            )
        )
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        approval_ids = tuple(
            deferred_resource_id(
                "approval-v1",
                self._tenant_id,
                commit.execution_id,
                expected_pending_tools.source_agent_run_id,
                item.tool_call_id,
            )
            for item in expected_pending_tools.approvals
        )
        call_ids = tuple(
            deferred_resource_id(
                "external-call-v1",
                self._tenant_id,
                commit.execution_id,
                expected_pending_tools.source_agent_run_id,
                item.tool_call_id,
            )
            for item in expected_pending_tools.calls
        )

        async def operation() -> ExecutionRecord:
            async def mutate(group: StateGroupTransaction) -> ExecutionRecord:
                execution_tx = group.transaction(self._execution.state_store)
                recovery_tx = group.transaction(approvals.state_store)
                execution = await self._execution.get_in_transaction(
                    execution_tx,
                    commit.execution_id,
                    tenant_id=self._tenant_id,
                )
                checkpoint = execution
                if (
                    execution is None
                    or checkpoint is None
                    or checkpoint.recovery is None
                    or execution.status is not ExecutionStatus.WAITING_DEFERRED
                    or execution.revision != commit.expected_revision
                    or execution.event_seq != commit.expected_event_seq
                    or checkpoint.recovery_state is not ExecutionRecoveryState.WAITING
                    or checkpoint.recovery.pending_tools != expected_pending_tools
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                if _graph_wait is not None:
                    if (execution.root_execution_id != commit.execution_id
                            or execution.session_id is not None or execution.parent_execution_id is not None
                            or execution.parent_invocation_id is not None or not execution.requires_task_invocation_capture
                            or execution.agent_run_seq < 1
                            or expected_pending_tools.source_agent_run_id != agent_run_id(
                                namespace=self._namespace, tenant_id=self._tenant_id, execution_id=commit.execution_id,
                                agent_run_seq=execution.agent_run_seq,
                            )):
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    prior = await graph_state(group)
                    if prior is None or tuple(prior) != ("waiting", frontier, None, True):
                        raise AIError(ErrorCode.STORAGE_CONFLICT)
                await approvals.cancel_pending_in_transaction(
                    recovery_tx,
                    approval_ids,
                    execution_id=commit.execution_id,
                    tenant_id=self._tenant_id,
                    decided_at=commit.requested_at,
                )
                await external_calls.cancel_pending_in_transaction(
                    recovery_tx,
                    call_ids,
                    execution_id=commit.execution_id,
                    tenant_id=self._tenant_id,
                    cancelled_at=commit.requested_at,
                )
                updated = await self._execution.request_cancel_in_transaction(
                    execution_tx,
                    commit,
                    expected_status=ExecutionStatus.WAITING_DEFERRED,
                    recovery=replace(checkpoint.recovery, pending_tools=None),
                )
                if graph_store is not None:
                    async def stop_graph(session):
                        stopped = await session.execute(row.update().where(
                            *predicate, occupied, row.c.state == "waiting", row.c.lease_until.is_(None),
                            row.c.result_json["checkpoint_id"].as_string() == checkpoint_id,
                        ).values(state="cancelling", lease_until=turns._now))
                        if stopped.rowcount != 1:
                            raise AIError(ErrorCode.STORAGE_CONFLICT)

                    await group.transaction(graph_store).run_sql(turns._context, stop_graph)
                return updated

            return await stores[0].storage_group.mutate(stores, mutate)

        async def readback() -> CommitObservation[ExecutionRecord]:
            async def read(group: StateGroupTransaction) -> CommitObservation[ExecutionRecord]:
                execution = await self._execution.get_in_transaction(
                    group.transaction(self._execution.state_store),
                    commit.execution_id, tenant_id=self._tenant_id,
                )
                if execution is None or execution.recovery is None:
                    return _partial_integrity()
                page = await self._events.list(
                    commit.execution_id, tenant_id=self._tenant_id,
                    after_event_seq=commit.expected_event_seq, limit=2,
                )
                items = page.items
                revision_delta = execution.revision - commit.expected_revision
                sequence_delta = execution.event_seq - commit.expected_event_seq
                if (
                    any(
                        event.execution_id != commit.execution_id
                        or event.event_seq != commit.expected_event_seq + index
                        for index, event in enumerate(items, 1)
                    )
                    or revision_delta < 0
                    or sequence_delta < 0
                    or revision_delta < sequence_delta
                    or items and items[-1].event_seq > execution.event_seq
                    or sequence_delta > 0 and not items
                ):
                    return _partial_integrity()
                own_cancellation = (
                    bool(items)
                    and items[0].event_type == ExecutionEventType.CANCEL_REQUESTED
                    and items[0].payload == {"operation_id": commit.operation_id}
                )
                pending_members = False
                for approval_id in approval_ids:
                    record = await approvals.get_in_transaction(
                        group.transaction(approvals.state_store),
                        approval_id, tenant_id=self._tenant_id,
                    )
                    if (
                        record is None
                        or record.approval_id != approval_id
                        or record.execution_id != commit.execution_id
                    ):
                        return _partial_integrity()
                    pending_members = pending_members or record.status is ApprovalStatus.PENDING
                for call_id in call_ids:
                    record = await external_calls.get_in_transaction(
                        group.transaction(external_calls.state_store),
                        call_id, tenant_id=self._tenant_id,
                    )
                    if (
                        record is None
                        or record.call_id != call_id
                        or record.execution_id != commit.execution_id
                    ):
                        return _partial_integrity()
                    pending_members = pending_members or record.status is ExternalCallStatus.PENDING
                if (
                    execution.status is ExecutionStatus.WAITING_DEFERRED
                    and execution.revision == commit.expected_revision
                    and execution.event_seq == commit.expected_event_seq
                    and execution.recovery_state is ExecutionRecoveryState.WAITING
                    and execution.recovery.pending_tools == expected_pending_tools
                ):
                    # Member resolution has its own owner and does not prove
                    # that this atomic cancellation command was published.
                    if _graph_wait is not None:
                        prior = await graph_state(group)
                        if prior is None or tuple(prior) != ("waiting", frontier, None, True):
                            return _partial_integrity()
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if not own_cancellation:
                    if items:
                        return CommitObservation(
                            DurableCommitState.NOT_COMMITTED,
                            error=AIError(ErrorCode.STORAGE_CONFLICT),
                        )
                    return CommitObservation(DurableCommitState.UNRESOLVED)
                if (
                    execution.status
                    in {
                        ExecutionStatus.CANCELLING,
                        ExecutionStatus.FINALIZING,
                        ExecutionStatus.SUCCEEDED,
                        ExecutionStatus.FAILED,
                        ExecutionStatus.CANCELLED,
                    }
                    and execution.event_seq >= commit.expected_event_seq + 1
                    and execution.recovery_state
                    in {ExecutionRecoveryState.ACTIVE, ExecutionRecoveryState.COMPLETED}
                    and execution.recovery.pending_tools is None
                    and execution.recovery.handoff_phase is RecoveryHandoffPhase.NONE
                    and execution.recovery.terminal_handoff is None
                ):
                    if pending_members:
                        return _partial_integrity()
                    if _graph_wait is not None:
                        observed = await graph_state(group)
                        if observed is None:
                            return CommitObservation(DurableCommitState.UNRESOLVED)
                        graph_phase, graph_payload, lease, active = observed
                        if (execution.status is not ExecutionStatus.CANCELLING or graph_phase != "cancelling"
                                or graph_payload != frontier or lease is None or not active):
                            return CommitObservation(DurableCommitState.UNRESOLVED)
                    return CommitObservation(DurableCommitState.COMMITTED, value=execution)
                return CommitObservation(DurableCommitState.UNRESOLVED)

            read_stores = _dedupe_stores((*stores, self._events.state_store))
            return await stores[0].storage_group.read_many(read_stores, read)

        owner_tasks = self._background_tasks if background_tasks is None else background_tasks
        outcome = await run_durable_commit(
            operation,
            readback,
            background_tasks=owner_tasks,
        )
        return _require_durable_record(outcome)

    async def mark_parked_graph_deferred_ready(
        self, expected_execution: ExecutionRecord, *, graph: _GraphDeferredWait, graph_id: str, node_id: str,
    ) -> bool:
        """Read the parked node's fence and retain it as a settlement precondition."""
        from ..task import TaskStatus

        states = await graph.task_repository.get_node_states(graph_id, (node_id,), tenant_id=self._tenant_id)
        if len(states) != 1 or states[0].execution_id != expected_execution.execution_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        node = states[0]
        if node.status is not TaskStatus.WAITING:
            return False
        return await self._mark_canonical_graph_deferred_ready(
            expected_execution, graph=graph, _queued_task=(graph_id, node_id, node.fence),
        )

    async def _mark_canonical_graph_deferred_ready(
        self, expected_execution: ExecutionRecord, *, graph: _GraphDeferredWait,
        _queued_task: tuple[str, str, int] | None = None,
    ) -> bool:
        """Make only a fully settled parked Graph frontier eligible for reacquisition."""
        from sqlalchemy import select
        from ._session_turn_sql import CanonicalDeferredFrontier
        from ._step_store import SqlStepStore
        from ._task_repository import TaskRepositoryImpl

        if self._checkpoint is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        repository, tools = self._execution, self._tools
        execution = expected_execution
        if (type(repository) is not ExecutionRepositoryImpl or type(tools) is not ToolRepositoryImpl
                or type(graph.step_store) is not SqlStepStore or type(graph.task_repository) is not TaskRepositoryImpl
                or (graph.task_lease is None) != (_queued_task is not None)
                or execution.execution_id != graph.key.turn_id or execution.root_execution_id != graph.key.turn_id
                or execution.session_id is not None or execution.parent_execution_id is not None
                or execution.parent_invocation_id is not None or not execution.requires_task_invocation_capture
                or execution.status is not ExecutionStatus.WAITING_DEFERRED
                or execution.recovery_state is not ExecutionRecoveryState.WAITING
                or execution.recovery is None or execution.recovery.pending_tools is None
                or execution.agent_run_seq < 1 or execution.producer_generation < 1
                or execution.native_step_source != graph.step_store.backup_source):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        pending = execution.recovery.pending_tools
        if pending.source_agent_run_id != agent_run_id(
            namespace=self._namespace, tenant_id=self._tenant_id, execution_id=execution.execution_id,
            agent_run_seq=execution.agent_run_seq,
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        graph.turns._require_checkpoint_store(graph.step_store)
        approvals, calls = self._checkpoint.approvals, self._checkpoint.external_calls
        execution_store = repository.state_store
        turn_store, predicate, occupied = self.graph_authority.turn_owner(graph.turns, graph.key, graph.generation)
        task_store = graph.task_repository.state_store
        if graph.task_lease is not None:
            launch = (graph.turns, graph.key, graph.generation, graph.task_repository, graph.task_lease)
            self.graph_authority.launch_stores(execution.execution_id, launch)
        stores = _dedupe_stores((execution_store, turn_store, task_store,
                                 approvals.state_store, calls.state_store, tools.state_store))
        if not _same_group(stores):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        row = graph.turns._turns
        exact = CanonicalDeferredFrontier.from_json(graph.key, graph.generation, {
            "checkpoint_id": graph.checkpoint_id,
            "approval_operation_ids": [item.operation_id for item in pending.approvals],
            "external_operation_ids": [item.operation_id for item in pending.calls],
            "operation_metadata": {item.operation_id: dict(item.metadata) for item in (*pending.approvals, *pending.calls)},
        }).to_json()
        statement = select(row.c.result_json).where(
            *predicate, occupied, row.c.state == "waiting", row.c.lease_until.is_(None),
        )

        async def mark(group: StateGroupTransaction) -> bool:
            transaction = group.transaction(execution_store)
            observed = await repository.get_observed_in_transaction(transaction, execution.execution_id, tenant_id=self._tenant_id)
            if observed is None or observed.value != execution:
                raise AIError(ErrorCode.STORAGE_CONFLICT)

            tool_tx = group.transaction(tools.state_store)
            settlements: list[tuple[ToolOperationRecord, StoredPayload | None, str | None, StoredPayload | None]] = []

            async def original(item) -> ToolOperationRecord:
                effect = await tools.get_operation_in_transaction(tool_tx, item.operation_id, tenant_id=self._tenant_id)
                if (effect is None or effect.execution_id != execution.execution_id
                        or effect.agent_run_id != pending.source_agent_run_id or effect.tool_call_id != item.tool_call_id
                        or effect.tool_name != item.tool_name or effect.arguments_digest != item.arguments_payload.digest):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "pending_tool_identity_or_argument_digest_mismatch"},
                    )
                return effect

            def settle_known(effect, result_payload, error_code, error_payload) -> bool:
                target = ToolOperationStatus.FAILED if result_payload is None else ToolOperationStatus.COMPLETED
                if effect.status is ToolOperationStatus.PENDING and effect.owner is None:
                    settlements.append((effect, result_payload, error_code, error_payload))
                    return True
                if effect.status is not target:
                    return False

                def identity(payload):
                    return None if payload is None else (payload.digest, payload.size)

                if (identity(effect.result_payload) != identity(result_payload)
                        or effect.error_code != error_code or identity(effect.error_payload) != identity(error_payload)):
                    raise AIError(ErrorCode.TOOL_RESULT_CONFLICT)
                return True

            def failure(message: str) -> StoredPayload:
                return StoredPayload.inline_bytes(canonical_json_bytes({
                    "version": 1, "kind": "tool_call_failed", "message": message,
                }))

            for item in pending.approvals:
                approval_id = deferred_resource_id(
                    "approval-v1", self._tenant_id, execution.execution_id, pending.source_agent_run_id, item.tool_call_id,
                )
                record = await approvals.get_in_transaction(
                    group.transaction(approvals.state_store), approval_id, tenant_id=self._tenant_id,
                )
                if (record is None or record.execution_id != execution.execution_id or record.approval_id != approval_id):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "pending_approval_receipt_missing_or_wrong_owner"},
                    )
                if record.status not in {ApprovalStatus.APPROVED, ApprovalStatus.DENIED}:
                    return False
                effect = await original(item)
                if record.status is ApprovalStatus.APPROVED:
                    if not ((effect.status is ToolOperationStatus.PENDING and effect.owner is None)
                            or effect.status in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}):
                        return False
                elif effect.status is not ToolOperationStatus.CANCELLED and not settle_known(
                    effect, None, ErrorCode.TOOL_EXECUTION_FAILED.value,
                    failure(record.decision_message or "The tool call was denied."),
                ):
                    return False

            for item in pending.calls:
                call_id = deferred_resource_id(
                    "external-call-v1", self._tenant_id, execution.execution_id, pending.source_agent_run_id, item.tool_call_id,
                )
                record = await calls.get_in_transaction(
                    group.transaction(calls.state_store), call_id, tenant_id=self._tenant_id,
                )
                if record is None or record.execution_id != execution.execution_id or record.call_id != call_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "external_call_receipt_missing_or_wrong_owner"},
                    )
                if record.status is not ExternalCallStatus.SUPPLIED or record.resolution_kind not in {"succeeded", "failed"}:
                    return False
                effect = await original(item)
                descriptor = record.result_payload
                if descriptor is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "external_call_tool_descriptor_missing"},
                    )
                if descriptor.kind != "inline" or descriptor.encoding not in {"json", "base64", "utf-8"}:
                    # This transaction never opens ObjectStore to hydrate a
                    # decision. The existing external settlement route does.
                    terminal = (ToolOperationStatus.COMPLETED if record.resolution_kind == "succeeded"
                                else ToolOperationStatus.FAILED)
                    if effect.status is not terminal:
                        return False
                    continue
                try:
                    value = descriptor.decode()
                    if descriptor.encoding == "base64":
                        value = json.loads(value)
                except (TypeError, ValueError) as error:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "supplied_external_call_result_invalid"},
                    ) from error
                if record.resolution_kind == "succeeded":
                    if record.supplied_at is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "supplied_external_call_timestamp_missing"},
                        )
                    payload = StoredPayload.inline_bytes(encode_model_messages((ModelRequest(parts=[ToolReturnPart(
                        "runtime", value, tool_call_id=effect.tool_operation_id, timestamp=record.supplied_at,
                    )]),)))
                    if not settle_known(effect, payload, None, None):
                        return False
                elif not isinstance(value, str):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "external_call_error_result_not_text"},
                    )
                elif not settle_known(effect, None, ErrorCode.TOOL_EXECUTION_FAILED.value, failure(value)):
                    return False

            execution_key = repository._key("execution", (execution.execution_id,))
            if await transaction.guard_record_revision(execution_key,
                    expected_storage_revision=observed.storage_revision) is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)

            async def ready(session):
                retained = await graph.step_store._capture_turn_checkpoint_row(
                    session, run_id=pending.source_agent_run_id,
                    conversation_id=graph.step_conversation_id, replay_key=graph.checkpoint_id,
                )
                if retained is None or retained[0]["state"] != "interrupted" or not retained[1].count:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                if await session.scalar(statement) != exact:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                changed = await session.execute(row.update().where(
                    *predicate, occupied, row.c.state == "waiting", row.c.lease_until.is_(None),
                ).values(state="ready"))
                if changed.rowcount != 1:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)

            # Only apply outcomes once all members are ready; a partially
            # resolved frontier does not commit standalone settlements.
            for effect, payload, code, error in settlements:
                await tools.settle_deferred_result_in_transaction(
                    tool_tx, effect, result_payload=payload, error_code=code, error_payload=error,
                )
            await group.transaction(turn_store).run_sql(graph.turns._context, ready)
            task_tx = group.transaction(task_store)
            if _queued_task is None:
                assert graph.task_lease is not None
                await graph.task_repository._guard_bound_execution_in_transaction(
                    task_tx, graph.task_lease, execution_id=execution.execution_id,
                )
            else:
                graph_id, node_id, fence = _queued_task
                await graph.task_repository.lease_commands.mark_bound_graph_deferred_ready_in_transaction(
                    task_tx, graph_id=graph_id, node_id=node_id, expected_fence=fence, execution_id=execution.execution_id,
                )
            return True

        return await execution_store.storage_group.mutate(stores, mark)

    async def claim_deferred_resume_checkpoint(
        self,
        *,
        execution_id: str,
        tenant_id: str,
        expected_execution_revision: int,
        expected_event_seq: int,
        expected_agent_run_seq: int,
        expected_pending_tools: PendingToolContinuation,
        background_tasks: "set[asyncio.Task[object]] | None" = None,
        recovery_operation: OperationLedgerInput | None = None,
        _graph_ready: "tuple[_GraphDeferredWait, int] | None" = None,
        _native_child: _NativeChildResume | None = None,
    ) -> ExecutionRecord:
        stores = [self._execution.state_store]
        operations = self._operations
        if _native_child is not None and (_graph_ready is not None or recovery_operation is not None):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if _graph_ready is not None:
            from sqlalchemy import select
            from ._session_turn_sql import CanonicalDeferredFrontier
            from ._step_store import SqlStepStore

            graph, lease_seconds = _graph_ready
            if (type(graph.step_store) is not SqlStepStore or graph.key.turn_id != execution_id
                    or type(lease_seconds) is not int or lease_seconds < 1
                    or tenant_id != self._tenant_id or graph.task_lease is None):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            graph.turns._require_checkpoint_store(graph.step_store)
            launch = (graph.turns, graph.key, graph.generation, graph.task_repository, graph.task_lease)
            stores.extend(self.graph_authority.launch_stores(execution_id, launch))
            turn_store, predicate, occupied = self.graph_authority.turn_owner(graph.turns, graph.key, graph.generation)
            row = graph.turns._turns
            expected_run = agent_run_id(namespace=self._namespace, tenant_id=tenant_id, execution_id=execution_id,
                                        agent_run_seq=expected_agent_run_seq)
            if expected_pending_tools.source_agent_run_id != expected_run:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            frontier = CanonicalDeferredFrontier.from_json(graph.key, graph.generation, {
                "checkpoint_id": graph.checkpoint_id,
                "approval_operation_ids": [item.operation_id for item in expected_pending_tools.approvals],
                "external_operation_ids": [item.operation_id for item in expected_pending_tools.calls],
                "operation_metadata": {item.operation_id: dict(item.metadata)
                    for item in (*expected_pending_tools.approvals, *expected_pending_tools.calls)},
            }).to_json()
            ready_slot = (*predicate, occupied, row.c.state == "ready", row.c.lease_until.is_(None))

        if recovery_operation is not None:
            if operations is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            stores.append(operations.state_store)
        stores = list(_dedupe_stores(stores))
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        next_sequence = expected_agent_run_seq + 1
        # Automatic Graph continuation already has the committed READY
        # frontier and live bound task lease. Its producer CAS creates the
        # unique claim; an explicit recovery operation still follows its ledger.
        producer_claim_id = recovery_operation.result_ref if recovery_operation is not None else uuid4().hex
        producer_generation = expected_execution_revision + 1
        next_agent_run_id = agent_run_id(
            namespace=self._namespace,
            tenant_id=tenant_id,
            execution_id=execution_id,
            agent_run_seq=next_sequence,
        )

        async def operation() -> ExecutionRecord:
            async def mutate(
                execution_tx: StateTransaction, group: StateGroupTransaction | None,
            ) -> ExecutionRecord:
                execution = await self._execution.get_in_transaction(
                    execution_tx,
                    execution_id,
                    tenant_id=tenant_id,
                )
                if recovery_operation is not None:
                    existing = await operations.get_in_transaction(
                        group.transaction(operations.state_store),
                        recovery_operation.operation_id, tenant_id=tenant_id,
                    )
                    if existing is not None:
                        if _graph_ready is not None:
                            # A previous producer receipt does not make this
                            # different invocation its dispatch owner.
                            raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False)
                        if not operation_identity_matches(existing, recovery_operation):
                            raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                        if execution is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "cancelling_execution_record_missing"},
                            )
                        return execution
                    validate_recovery_operation(
                        recovery_operation, execution_id=execution_id,
                        tenant_id=tenant_id, producer=True,
                    )
                checkpoint = execution
                if (
                    execution is None
                    or checkpoint is None
                    or checkpoint.recovery is None
                    or execution.status is not ExecutionStatus.WAITING_DEFERRED
                    or execution.revision != expected_execution_revision
                    or execution.event_seq != expected_event_seq
                    or execution.agent_run_seq != expected_agent_run_seq
                    or checkpoint.recovery_state is not ExecutionRecoveryState.WAITING
                    or checkpoint.recovery.pending_tools != expected_pending_tools
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                if _native_child is not None:
                    _native_child.require_deferred_child(execution)
                if _graph_ready is not None and (
                    execution.root_execution_id != execution_id or execution.session_id is not None
                    or execution.parent_execution_id is not None or execution.parent_invocation_id is not None
                    or not execution.requires_task_invocation_capture or not execution.restart_checkpoints
                    or execution.native_step_source is None or execution.native_step_source != graph.step_store.backup_source
                ):
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                updated_execution = (
                    await self._execution.claim_deferred_resume_in_transaction(
                        execution_tx,
                        execution_id,
                        tenant_id=tenant_id,
                        expected_revision=expected_execution_revision,
                        expected_event_seq=expected_event_seq,
                        expected_agent_run_seq=expected_agent_run_seq,
                        producer_claim_id=producer_claim_id,
                        recovery=replace(checkpoint.recovery, agent_run_id=next_agent_run_id,
                                         source_agent_run_id=expected_pending_tools.source_agent_run_id),
                    )
                )
                if recovery_operation is not None:
                    await operations.append_in_transaction(
                        group.transaction(operations.state_store), recovery_operation,
                    )
                if _graph_ready is not None:
                    async def claim_turn(session):
                        if await session.scalar(select(row.c.result_json).where(*ready_slot)) != frontier:
                            raise AIError(ErrorCode.STORAGE_CONFLICT)
                        retained = await graph.step_store._capture_turn_checkpoint_row(
                            session, run_id=expected_run, conversation_id=graph.step_conversation_id,
                            replay_key=graph.checkpoint_id,
                        )
                        if retained is None or retained[0]["state"] != "interrupted" or not retained[1].count:
                            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                        changed = await session.execute(row.update().where(*ready_slot).values(
                            state="accepted", generation=graph.generation + 1,
                            lease_until=graph.turns._now + lease_seconds, result_json=None,
                        ))
                        if changed.rowcount != 1:
                            raise AIError(ErrorCode.STORAGE_CONFLICT)

                    await group.transaction(turn_store).run_sql(graph.turns._context, claim_turn)
                    await graph.task_repository._guard_bound_execution_in_transaction(
                        group.transaction(graph.task_repository.state_store), graph.task_lease, execution_id=execution_id,
                    )
                return updated_execution

            if _native_child is not None:
                return await _native_child.guard_deferred_resume(
                    self._execution.state_store, lambda transaction: mutate(transaction, None),
                )
            return await stores[0].storage_group.mutate(
                stores, lambda group: mutate(group.transaction(self._execution.state_store), group),
            )

        async def readback() -> CommitObservation[ExecutionRecord]:
            if _graph_ready is not None or _native_child is not None:
                # A lost ACK must not launch a producer or replay any effect.
                # The caller can reconcile through the existing exact ledgers.
                return CommitObservation(DurableCommitState.UNRESOLVED)
            if recovery_operation is not None:
                existing = await operations.get(recovery_operation.operation_id, tenant_id=tenant_id)
                if existing is None:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if not operation_identity_matches(existing, recovery_operation):
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.IDEMPOTENCY_CONFLICT),
                    )
                current = await read_execution(self._execution, execution_id, tenant_id=tenant_id)
                if current is None:
                    return _partial_integrity()
                return CommitObservation(DurableCommitState.COMMITTED, value=current)
            execution = await read_execution(self._execution, execution_id, tenant_id=tenant_id)
            checkpoint = execution
            if execution is None or checkpoint is None or checkpoint.recovery is None:
                return _partial_integrity()
            own_claim = (
                execution is not None
                and execution.producer_generation == producer_generation
                and execution.producer_claim_id == producer_claim_id
            )
            if (
                own_claim
                and execution.status is ExecutionStatus.STARTED
                and execution.agent_run_seq == next_sequence
                and checkpoint.recovery_state is ExecutionRecoveryState.ACTIVE
                and checkpoint.recovery.agent_run_id == next_agent_run_id
                and checkpoint.recovery.source_agent_run_id == expected_pending_tools.source_agent_run_id
                and checkpoint.recovery.pending_tools == expected_pending_tools
            ):
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=execution,
                )
            if (
                execution.status is ExecutionStatus.WAITING_DEFERRED
                and execution.revision == expected_execution_revision
                and checkpoint.recovery.pending_tools == expected_pending_tools
            ):
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if not own_claim:
                return CommitObservation(
                    DurableCommitState.NOT_COMMITTED,
                    error=AIError(ErrorCode.STORAGE_CONFLICT, retryable=False),
                )
            return _partial_integrity()

        owner_tasks = self._background_tasks if background_tasks is None else background_tasks
        outcome = await run_durable_commit(
            operation,
            readback,
            background_tasks=owner_tasks,
        )
        return _require_durable_record(outcome)


def _require_durable_record(
    outcome: DurableCommitResult[ExecutionRecord],
) -> ExecutionRecord:
    if outcome.state is DurableCommitState.COMMITTED:
        if outcome.value is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "confirmed_durable_record_missing"},
            )
        if outcome.cancelled:
            raise asyncio.CancelledError
        return outcome.value
    if outcome.state is DurableCommitState.NOT_COMMITTED:
        if outcome.error is not None:
            raise outcome.error
        raise AIError(ErrorCode.STORAGE_CONFLICT)
    if outcome.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "durable_record_commit_partially_visible"},
        ) from outcome.error
    raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "durable_record_confirmation"}) from outcome.error


__all__ = ["DeferredStateCommands"]
