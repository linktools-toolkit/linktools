#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Named state commands for multi-record Runtime checkpoints."""

import asyncio
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from linktools.core import environ

from ..core import (
    ExecutionEventType,
    ExecutionLineageKind,
    ExecutionStatus,
    IdempotencyStatus,
    ToolOperationStatus,
    agent_run_id,
)
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload, sql_observation_phase
from ..steps import native_store_key
from pydantic_ai.messages import ModelMessage
from ._execution_content import select_native_text_reference
from ._message_root import NativeMessageRoot, NativeTextReference
from .contracts import ArchivedContextBlock
from ._archive import ContentArchive, PreparedArchive, archive_content_scope
from ..session import SessionTurnRef
from .contracts import (
    AgentAttemptClaim,
    BudgetRepository,
    ConversationCursor,
    ConversationHistoryRecord,
    ConversationHistoryRepository,
    EventRepository,
    ExecutionCancelRequestCommit,
    ExecutionEventAppend,
    ExecutionRecord,
    ExecutionHistorySealRecord,
    ResultRecord,
    ExecutionRepository,
    ExecutionStartClaim,
    ExecutionStartReservation,
    ExecutionTerminalPublication,
    ExecutionTerminalWriteReceipt,
    IdempotencyRecord,
    RuntimePayloadRef,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    OperationLedgerRepository,
    ExecutionRecoveryDetail,
    CheckpointRepositories,
    ExecutionRecoveryState,
    RecoveryHandoffPhase,
    RecoveryTerminalHandoff,
    RecoveryTerminalOutcome,
    SessionRecord,
    SessionTurnAfterImage,
    SessionRepository,
    ToolOperationRecord,
)
from .durability import (
    CommitObservation,
    DurableCommitState,
    run_durable_commit,
)
from ._execution_commands import _execution_history_seal
from ._execution_repository import ExecutionRepositoryImpl
from .turns import SourceTurnWriteFence
from ._model_interaction_store import ModelInteractionStateStepArchive
from ._conversation_repositories import (
    ConversationHistoryRepositoryImpl,
    SessionRepositoryImpl,
)
from ._checkpoint_repositories import ToolRepositoryImpl
from ._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
    StepEvent,
)
from ._step_projection_contracts import (
    ExecutionTerminalSealPlan,
    PreparedExecutionProjection,
    PreparedAgentRunCheckpoint,
    PreparedAgentRunCheckpointBatch,
)
from ._step_archive import StateStepArchive
from ._repository_common import (
    dedupe_stores as _dedupe_stores,
    read_execution,
    same_group as _same_group,
)
from ._tool_commands import ToolStateCommands
from ._graph_turn_authority import GraphTurnAuthority
from ._start_commands import StartStateCommands
from ._command_support import commit_or_raise, load_command_session
from ._deferred_commands import DeferredStateCommands
from .state import (
    Observed,
    GroupRecordReader,
    StateGroupTransaction,
    StateStore,
    StateTransaction,
    state_store_key,
)

_logger = environ.get_logger("ai.runtime.state.commands")


def _same_execution_except_hold_metadata(
    current: ExecutionRecord, expected: ExecutionRecord,
) -> bool:
    """Holds share the revision counter without changing execution semantics."""
    return (
        current.revision >= expected.revision
        and replace(
            current,
            revision=expected.revision,
            updated_at=expected.updated_at,
            dependency_hold_ids=expected.dependency_hold_ids,
        ) == expected
    )


def _copy_archive_union(values: Sequence[PreparedArchive]) -> PreparedArchive:
    """Combine values without consuming a caller's preparation receipts."""
    unique = {id(value): value for value in values}
    return PreparedArchive.combine(tuple(
        PreparedArchive(owner=value.owner, records=dict(value.records), nodes=dict(value.nodes),
                        native_messages=dict(value.native_messages), native_publishers=dict(value.native_publishers))
        for value in unique.values()
    ))


def _timeline_turn_message_range(
    history: ConversationHistoryRecord,
    prepared: PreparedAgentRunCheckpointBatch,
    expected_cursor: ConversationCursor | None,
) -> tuple[int, int]:
    if not prepared.checkpoints:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "checkpoints_disabled_for_requested_message_range"},
        )
    local_start = min(
        (chunk.first_message_index for chunk in prepared.checkpoints[0].chunks),
        default=None,
    )
    end = history.inherited_message_count + prepared.target_transcript_message_count
    if local_start is not None:
        start = history.inherited_message_count + local_start
    elif expected_cursor is None:
        if history.inherited_message_count != 0:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "inherited_messages_on_new_checkpoint_history"},
            )
        start = 0
    elif expected_cursor.message_count is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "checkpoint_cursor_message_count_missing"},
        )
    else:
        start = expected_cursor.message_count
    if end <= start:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "checkpoint_message_range_empty_or_reversed"},
        )
    return start, end


if TYPE_CHECKING:
    from ._execution_authority import ExecutionAuthority
    from ..core import JsonValue
    from ._session_turn_sql import SessionTurnKey, SqlSessionTurns, TerminalState
    from ._step_store import SqlStepStore
    from .capabilities import RuntimeCapabilityWrites, PreparedCapabilityWrites
    from ._task_repository import TaskRepositoryImpl, _TaskGraphCancelOwner
    from ..task._graph import TaskLease


@dataclass(frozen=True, slots=True)
class TerminalConversationWrite:
    """The conversation publication and admitted session timeline, when present."""

    session_id: str | None = None
    session_turn: SessionTurnRef | None = None
    expected_cursor: ConversationCursor | None = None
    next_cursor: ConversationCursor | None = None
    run: AgentRunRecord | None = None
    checkpoint: AgentRunCheckpoint | None = None
    message_range: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class TerminalTraceWrite:
    """The selected terminal Trace run, events, checkpoints and projections."""

    run: AgentRunRecord | None = None
    events: Sequence[StepEvent] = ()
    checkpoints: Sequence[AgentRunCheckpoint] = ()
    projections: Sequence[PreparedExecutionProjection] = ()


class _TerminalArchivePreparation(NamedTuple):
    """Archive and history facts prepared before the terminal transaction."""

    stores: list[StateStore]
    terminal_archives: tuple[StateStepArchive, ...]
    shared_archive: PreparedArchive | None
    execution_archive_scope: str
    shared_execution_scope: bool
    conversation_checkpoint: AgentRunCheckpoint | None
    prepared_conversation: PreparedAgentRunCheckpointBatch | tuple[()]
    timeline_history: ConversationHistoryRecord | None
    timeline_range: tuple[int, int] | None
    next_cursor: ConversationCursor | None
    prepared_execution: PreparedAgentRunCheckpointBatch | tuple[()]


class StateCommands:
    """Named semantic commands that may enlist several Runtime domains."""

    def __init__(
        self,
        execution: ExecutionRepository,
        *,
        namespace: str,
        events: EventRepository,
        operations: OperationLedgerRepository | None = None,
        conversation: SessionRepository | None = None,
        checkpoint: CheckpointRepositories | None = None,
        conversation_history: ConversationHistoryRepository | None = None,
        tools: object | None = None,
        budgets: BudgetRepository | None = None,
        conversation_run_store: StateStepArchive | None = None,
        execution_run_store: StateStepArchive | None = None,
        background_tasks: "set[asyncio.Task[object]]",
        observe_cancellation: bool = True,
        capability_writes: "RuntimeCapabilityWrites | None" = None,
    ) -> None:
        self._execution = execution
        self._namespace = namespace
        self._tenant_id = execution.tenant_id
        self._events = events
        self._operations = operations
        self._conversation = conversation
        self._checkpoint = checkpoint
        self._conversation_history = conversation_history
        self._tools = tools
        self._budgets = budgets
        self._conversation_run_store = conversation_run_store
        self._execution_run_store = execution_run_store
        self._background_tasks = background_tasks
        self._capability_writes = capability_writes
        self.graph_authority = GraphTurnAuthority(execution, namespace=namespace, tools=tools)
        self.start_commands = StartStateCommands(
            execution, namespace=namespace, events=events, operations=operations,
            conversation=conversation, tools=tools, background_tasks=background_tasks,
            graph_authority=self.graph_authority,
        )
        self.deferred_commands = DeferredStateCommands(
            execution, namespace=namespace, checkpoint=checkpoint, events=events,
            operations=operations, tools=tools, background_tasks=background_tasks,
            graph_authority=self.graph_authority,
        )
        self.tool_commands = ToolStateCommands(
            execution, checkpoint=checkpoint, tools=tools, budgets=budgets,
            background_tasks=background_tasks, observe_cancellation=observe_cancellation,
        )


    async def _promote_history_in_transaction(
        self,
        transaction: StateTransaction,
        session: SessionRecord,
        prepared: PreparedAgentRunCheckpoint,
    ) -> ConversationHistoryRecord:
        if self._conversation_history is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        history_id = session.history_id or prepared.owner_id
        history = await self._conversation_history.get_in_transaction(
            transaction,
            history_id,
            tenant_id=self._tenant_id,
        )
        if history is None:
            history = ConversationHistoryRecord(
                history_id=history_id,
                session_id=session.session_id,
                parent_history_id=None,
                prefix_index_head_id=None,
                inherited_message_count=0,
            )
            await self._conversation_history.create_in_transaction(
                transaction,
                history,
            )
        return history


    async def commit_cancel_checkpoint(
        self,
        commit: ExecutionCancelRequestCommit,
        *,
        expected_status: ExecutionStatus,
        audit_events: Sequence[ExecutionEventAppend] = (),
        producer_generation: int | None = None,
        background_tasks: "set[asyncio.Task[object]] | None" = None,
    ) -> ExecutionRecord:
        expected_events = tuple(audit_events) + (
            ExecutionEventAppend(
                ExecutionEventType.CANCEL_REQUESTED,
                {"operation_id": commit.operation_id},
            ),
        )
        target_revision = commit.expected_revision + len(expected_events)
        target_sequence = commit.expected_event_seq + len(expected_events)

        async def operation() -> ExecutionRecord:
            if producer_generation is None:
                return await self._execution.request_cancel(commit, pending_events=audit_events)

            async def mutate(transaction: StateTransaction) -> ExecutionRecord:
                await self._execution.require_execution_producer_in_transaction(
                    transaction, commit.execution_id,
                    expected_producer_generation=producer_generation,
                )
                return await self._execution.request_cancel_in_transaction(
                    transaction, commit, expected_status=expected_status,
                    pending_events=audit_events,
                )

            return await self._execution.state_store.mutate(mutate)

        async def readback() -> CommitObservation[ExecutionRecord]:
            try:
                execution = await read_execution(self._execution,
                    commit.execution_id,
                    tenant_id=self._tenant_id,
                )
                if execution is None:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "cancellation_readback_execution_missing"},
                        ),
                    )
                page = await self._events.list(
                    commit.execution_id,
                    tenant_id=self._tenant_id,
                    after_event_seq=commit.expected_event_seq,
                    limit=len(expected_events) + 1,
                )
                items = page.items
                if any(
                    event.event_seq != commit.expected_event_seq + index
                    for index, event in enumerate(items, 1)
                ):
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "cancellation_events_not_contiguous"},
                        ),
                    )
                revision_delta = execution.revision - commit.expected_revision
                sequence_delta = execution.event_seq - commit.expected_event_seq
                if (
                    revision_delta < 0
                    or sequence_delta < 0
                    or revision_delta < sequence_delta
                    or items and items[-1].event_seq > execution.event_seq
                ):
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "cancellation_revision_or_event_watermark_inconsistent"},
                        ),
                    )

                prefix = items[:len(expected_events)]
                prefix_matches = (
                    len(prefix) == len(expected_events)
                    and all(
                        actual.event_type == expected.event_type
                        and actual.payload == expected.payload
                        for actual, expected in zip(prefix, expected_events)
                    )
                )
                if prefix_matches:
                    if (
                        execution.revision < target_revision
                        or execution.event_seq < target_sequence
                    ):
                        return CommitObservation(
                            DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                            error=AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "cancellation_write_partially_visible"},
                            ),
                        )
                    if execution.status in {
                        ExecutionStatus.CANCELLING,
                        ExecutionStatus.FINALIZING,
                        ExecutionStatus.SUCCEEDED,
                        ExecutionStatus.FAILED,
                        ExecutionStatus.CANCELLED,
                    }:
                        return CommitObservation(DurableCommitState.COMMITTED, value=execution)
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "cancellation_event_prefix_without_matching_execution"},
                        ),
                    )

                if revision_delta == 0 and sequence_delta == 0:
                    if execution.status is expected_status and not items:
                        return CommitObservation(DurableCommitState.NOT_COMMITTED)
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "cancellation_events_without_revision_advance"},
                        ),
                    )

                if sequence_delta > 0 and not items:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "cancellation_event_watermark_without_readable_events"},
                        ),
                    )
                return CommitObservation(
                    DurableCommitState.NOT_COMMITTED,
                    error=AIError(ErrorCode.STORAGE_CONFLICT),
                )
            except AIError as error:
                if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=error,
                    )
                return CommitObservation(DurableCommitState.UNRESOLVED, error=error)

        owner_tasks = (
            self._background_tasks
            if background_tasks is None
            else background_tasks
        )
        outcome = await run_durable_commit(
            operation,
            readback,
            background_tasks=owner_tasks,
        )
        if outcome.state is DurableCommitState.COMMITTED:
            if outcome.value is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "cancellation_confirmed_without_execution"},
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
                safe_details={"phase": "runtime_commit", "reason": "cancellation_commit_partially_visible"},
            ) from outcome.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "cancel_checkpoint_commit"}) from outcome.error


    def _pending_tool_store(self, operations: Sequence[ToolOperationRecord]) -> tuple[StateStore, ...]:
        if not operations:
            return ()
        if self._tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        return (self._tools.state_store,)

    async def _materialize_pending_tools(
        self, execution: ExecutionRecord, operations: Sequence[ToolOperationRecord], *,
        read_only: bool, terminal: bool, transaction: StateTransaction | None = None,
    ) -> None:
        if not operations:
            return
        if self._tools is None or execution.agent_run_seq != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "deferred_tools_require_tool_store_and_first_agent_run"},
            )
        expected_run = agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                                    execution_id=execution.execution_id, agent_run_seq=1)
        if len({value.tool_operation_id for value in operations}) != len(operations):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "duplicate_pending_tool_operation_ids"},
            )
        batch_tools = (self._tools if transaction is not None and not read_only and terminal
                       and type(self._tools) is ToolRepositoryImpl else None)
        for value in operations:
            if (value.execution_id != execution.execution_id or value.agent_run_id != expected_run
                    or value.binding_digest != execution.binding_digest or not value.replay_safe
                    or value.producer_generation != execution.producer_generation
                    or value.owner != (None if value.status is ToolOperationStatus.PENDING else execution.producer_claim_id)
                    or isinstance(value.fence, bool) or not isinstance(value.fence, int) or value.fence < 1
                    or terminal and value.status not in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_tool_owner_binding_fence_or_state_mismatch"},
                )
            if batch_tools is not None:
                continue
            actual = (await self._tools.get_operation(value.tool_operation_id, tenant_id=self._tenant_id)
                      if read_only else await self._tools.reserve(value))
            if actual != value:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "stored_pending_tool_operation_differs"},
                )

        if batch_tools is not None:
            assert transaction is not None
            actual = await batch_tools.reserve_many_in_transaction(transaction, operations)
            if actual != tuple(operations):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "deferred_tool_frontier_readback_differs"},
                )

    @sql_observation_phase("persistence.terminal.receipt_lookup")
    async def read_pending_turn(
        self, reservation: ExecutionStartReservation, *, expected_session: SessionRecord | None,
        tool_operations: Sequence[ToolOperationRecord] = (),
    ) -> ExecutionTerminalCommitResult | None:
        """Confirm a terminal turn from source without retrying its write."""
        if (not reservation.execution.conversation
                or reservation.execution.session_id != (None if expected_session is None else expected_session.session_id)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_reservation_conversation_or_session_mismatch"},
            )
        stores = [self._execution.state_store, *self._pending_tool_store(tool_operations)]
        if expected_session is not None:
            stores.append(self._conversation.state_store)
        elif not reservation.execution.durable_trace:
            if self._conversation_run_store is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            stores.extend(self._conversation_run_store.transaction_stores)
        if reservation.execution.durable_trace:
            if self._execution_run_store is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            stores.extend(self._execution_run_store.transaction_stores)
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

        async def read(group: StateGroupTransaction) -> ExecutionTerminalCommitResult | None:
            return await self._read_pending_turn_in_group(
                group, reservation, expected_session, tool_operations=tool_operations,
            )

        return await stores[0].storage_group.read_many(stores, read)

    async def _read_pending_turn_in_group(
        self, group: StateGroupTransaction, reservation: ExecutionStartReservation,
        expected_session: SessionRecord | None, *, tool_operations: Sequence[ToolOperationRecord] = (),
    ) -> ExecutionTerminalCommitResult | None:
        result = await self._execution.pending_turn_result_in_transaction(
            group.transaction(self._execution.state_store), reservation,
        )
        if result is None:
            return None
        execution = result.execution
        if (not execution.conversation or not execution.retention_closed
                or execution.session_id != reservation.execution.session_id):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_execution_not_closed_or_wrong_session"},
            )
        recovery = execution.recovery
        expected_run_id = (None if execution.agent_run_seq == 0 else agent_run_id(
            namespace=self._namespace, tenant_id=self._tenant_id,
            execution_id=execution.execution_id, agent_run_seq=execution.agent_run_seq,
        ))
        if (recovery is None or execution.recovery_state is not ExecutionRecoveryState.COMPLETED
                or recovery.agent_run_id != expected_run_id):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_recovery_record_missing_incomplete_or_wrong_run"},
            )
        if execution.durable_trace:
            seal = await self._execution.get_history_seal(execution.execution_id, tenant_id=self._tenant_id)
            run_ids = () if expected_run_id is None else (expected_run_id,)
            heads = await self._execution_run_store.execution_history_heads(run_ids)
            if (seal is None or execution.history_seal_digest != seal.seal_digest
                    or seal.execution_event_high_water != execution.event_seq):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_history_seal_missing_or_wrong_watermark"},
                )
            empty_failure = not seal.run_heads and execution.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}
            if not empty_failure and seal.run_heads != tuple(heads[run_id] for run_id in run_ids):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "history_seal_agent_run_heads_differ"},
                )
            for run_id in run_ids:
                run = await self._execution_run_store.get_agent_run(agent_run_id=run_id)
                if (run is None) != empty_failure:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "run_presence_does_not_match_empty_failure"},
                    )
        if (expected_session is None and not execution.durable_trace
                and execution.status is ExecutionStatus.SUCCEEDED):
            archive = self._conversation_run_store
            if archive is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_turn_archive_missing"},
                )
            run = await archive.get_agent_run(agent_run_id=expected_run_id)
            checkpoint = await archive.latest_checkpoint(agent_run_id=expected_run_id)
            if (run is None or checkpoint is None or checkpoint.state != "complete"
                    or checkpoint.pending_request_index is not None or checkpoint.agent_run_id != run.agent_run_id
                    or run.parent_agent_run_id is not None or run.agent_id != execution.agent_id
                    or not await archive.verify_checkpoint_projection(
                        agent_run_id=run.agent_run_id, checkpoint=checkpoint,
                    )
                    or await archive.transcript_message_count_for_run(run) != len(checkpoint.messages)):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_turn_checkpoint_or_transcript_does_not_match_run"},
                )
        if expected_session is not None:
            transaction = group.transaction(self._conversation.state_store)
            session = await self._conversation.get_in_transaction(
                transaction, expected_session.session_id, tenant_id=self._tenant_id,
            )
            committed = await self._conversation.pending_turn_commit_in_transaction(
                transaction, session_id=expected_session.session_id, execution_id=execution.execution_id,
            )
            successful = execution.status is ExecutionStatus.SUCCEEDED
            if (session is None or committed is None or session.history_id != expected_session.history_id
                    or (result.result.output is not None) != successful):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "committed_turn_session_history_or_result_mismatch"},
                )
            if successful:
                if (execution.conversation_agent_run_id is None
                        or committed.end_message_index <= committed.start_message_index):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "successful_turn_agent_run_or_message_range_missing"},
                    )
            elif committed.start_message_index != 0 or committed.end_message_index != 0:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "failed_turn_has_committed_message_range"},
                )
        if execution.execution_id == reservation.execution.execution_id:
            await self._materialize_pending_tools(execution, tool_operations, read_only=True, terminal=True)
        return result

    async def read_pending_turn_promotion(
        self, reservation: ExecutionStartReservation, *, expected_session: SessionRecord | None,
        captured_input_context: RuntimePayloadRef | None, producer_claim_id: str,
        tool_operations: Sequence[ToolOperationRecord] = (),
    ) -> ExecutionRecord | None:
        """Confirm only the caller's first durable promotion receipt."""
        if not isinstance(producer_claim_id, str) or not producer_claim_id.strip():
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_promotion_claim_id_missing"},
            )
        initial, identity = reservation.execution, reservation.idempotency
        if initial.session_id != (None if expected_session is None else expected_session.session_id):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_promotion_session_mismatch"},
            )
        stores = [self._execution.state_store, *self._pending_tool_store(tool_operations)]
        if expected_session is not None:
            stores.append(self._conversation.state_store)
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        claim = ExecutionStartClaim(initial.execution_id, 0, 0, identity.scope,
                                    identity.idempotency_key, identity.request_digest, initial.created_at)

        async def read(group: StateGroupTransaction) -> ExecutionRecord | None:
            idempotency = await self._execution.get_start_idempotency(claim)
            if idempotency is None:
                return None
            if (idempotency.request_digest != identity.request_digest
                    or idempotency.resource_kind != identity.resource_kind):
                raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
            if (idempotency.resource_id != initial.execution_id
                    or idempotency.status is not IdempotencyStatus.STARTED):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            execution = await self._execution.get_in_transaction(
                group.transaction(self._execution.state_store), initial.execution_id, tenant_id=self._tenant_id,
            )
            recovery = None if execution is None else execution.recovery
            prepared = captured_input_context is not None
            if (execution is None or recovery is None
                    or execution.status is not ExecutionStatus.STARTED
                    or execution.session_id != initial.session_id or execution.event_seq != 1
                    or execution.revision != (3 if prepared else 1)
                    or execution.agent_run_seq != (1 if prepared else 0)
                    or execution.input_context != (captured_input_context if prepared else initial.input_context)
                    or execution.recovery_state is not (ExecutionRecoveryState.ACTIVE if prepared else ExecutionRecoveryState.ADMITTED)
                    or recovery.agent_run_id != (agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                                                              execution_id=initial.execution_id, agent_run_seq=1)
                                                 if prepared else None)
                    or (prepared and (execution.producer_generation != 2 or execution.producer_claim_id != producer_claim_id))
                    or (not prepared and (execution.producer_claim_id is not None or execution.producer_generation != 0))):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if expected_session is not None:
                transaction = group.transaction(self._conversation.state_store)
                session = await self._conversation.get_in_transaction(
                    transaction, expected_session.session_id, tenant_id=self._tenant_id,
                )
                if (session.active_execution_id != initial.execution_id
                        or session.continuation != expected_session.continuation):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            await self._materialize_pending_tools(execution, tool_operations, read_only=True, terminal=False)
            return execution

        return await stores[0].storage_group.read_many(stores, read)

    async def promote_pending_turn(
        self, reservation: ExecutionStartReservation, *,
        expected_session: SessionRecord | None, captured_input_context: RuntimePayloadRef | None,
        producer_claim_id: str | None = None,
        context_write: tuple[ContentArchive, PreparedArchive] | None = None,
        tool_operations: Sequence[ToolOperationRecord] = (),
        authority: "ExecutionAuthority | None" = None,
    ) -> ExecutionRecord:
        """Confirm durable producer ownership before a local turn performs effects."""
        producer_claim_id = uuid4().hex if producer_claim_id is None else producer_claim_id
        if not isinstance(producer_claim_id, str) or not producer_claim_id.strip():
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_promotion_claim_id_missing"},
            )
        if expected_session is not None:
            self._require_conversation()
        initial = reservation.execution
        if (type(self._execution) is not ExecutionRepositoryImpl
                or (expected_session is not None and type(self._conversation) is not SessionRepositoryImpl)):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if (initial.status is not ExecutionStatus.PENDING_START or initial.revision != 0
                or initial.event_seq != 0 or initial.agent_run_seq != 0
                or initial.binding_kind != "agent" or initial.parent_execution_id is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_promotion_not_at_unstarted_root_agent"},
            )
        if expected_session is None:
            if (initial.session_id is not None or initial.conversation_agent_run_id is not None
                    or initial.previous_execution_id is not None or initial.fork_base_execution_id is not None
                    or initial.lineage_kind is not ExecutionLineageKind.RUN
                    or initial.root_execution_id != initial.execution_id):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "standalone_pending_turn_has_conversation_lineage"},
                )
        elif (initial.session_id != expected_session.session_id
              or expected_session.active_execution_id is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_promotion_session_mismatch_or_occupied"},
            )
        stores = [self._execution.state_store, *self._pending_tool_store(tool_operations)]
        if expected_session is not None:
            stores.append(self._conversation.state_store)
        stores = tuple(_dedupe_stores(stores))
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        await self._execution.prepare_content(initial)
        identity = reservation.idempotency
        claim = ExecutionStartClaim(initial.execution_id, 0, 0, identity.scope,
                                    identity.idempotency_key, identity.request_digest,
                                    initial.created_at)
        resolved: ExecutionRecord | None = None
        rejected = False

        async def mutate(group: StateGroupTransaction) -> ExecutionRecord:
            nonlocal resolved, rejected
            if expected_session is not None:
                session_transaction = group.transaction(self._conversation.state_store)
                session = await self._conversation.get_in_transaction(
                    session_transaction, expected_session.session_id, tenant_id=self._tenant_id,
                )
                if session != expected_session:
                    rejected = True
                    raise AIError(ErrorCode.SESSION_BUSY)
            try:
                reserved = await self._execution.reserve_start(reservation, authority=authority)
            except AIError as error:
                if error.code is ErrorCode.IDEMPOTENCY_CONFLICT:
                    rejected = True
                raise
            if not reserved.created:
                rejected = True
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            started = await self.start_commands.commit_start_attempt_checkpoint(
                claim,
                session_id=None if expected_session is None else expected_session.session_id,
                expected_cursor=None if expected_session is None else expected_session.continuation,
            )
            if captured_input_context is None:
                resolved = started
            else:
                activated = await self.start_commands._commit_agent_attempt_checkpoint(
                    AgentAttemptClaim(initial.execution_id, started.revision, 0,
                                      ExecutionRecoveryState.ADMITTED),
                    prepared_input_context=captured_input_context, producer_claim_id=producer_claim_id,
                    context_write=context_write,
                )
                resolved = activated.value
            confirmed_execution = resolved
            if (captured_input_context is not None
                    and (confirmed_execution.producer_claim_id != producer_claim_id
                         or confirmed_execution.producer_generation != 2)):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_promotion_claim_or_generation_not_confirmed"},
                )
            await self._materialize_pending_tools(confirmed_execution, tool_operations, read_only=False, terminal=False)
            return resolved

        async def operation() -> object:
            return await stores[0].storage_group.mutate(stores, mutate)

        async def readback() -> CommitObservation[object]:
            nonlocal resolved
            if rejected:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            try:
                observed = await self.read_pending_turn_promotion(
                    reservation, expected_session=expected_session,
                    captured_input_context=captured_input_context, producer_claim_id=producer_claim_id,
                    tool_operations=tool_operations,
                )
            except AIError as error:
                if error.code is ErrorCode.IDEMPOTENCY_CONFLICT:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED, error=error)
                if error.code is ErrorCode.STORAGE_CONFLICT:
                    own_execution = await self._execution.get(initial.execution_id, tenant_id=self._tenant_id)
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED if own_execution is None else DurableCommitState.UNRESOLVED,
                        error=error,
                    )
                raise
            if observed is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            resolved = observed
            return CommitObservation(DurableCommitState.COMMITTED, value=observed)

        await commit_or_raise(operation, readback, background_tasks=self._background_tasks)
        assert resolved is not None
        return resolved

    @sql_observation_phase("persistence.terminal.pending_commit")
    async def commit_pending_turn(
        self, reservation: ExecutionStartReservation, commit: ExecutionTerminalCommit, *,
        expected_session: SessionRecord | None = None, next_cursor: ConversationCursor | None = None,
        conversation_agent_run: AgentRunRecord | None = None,
        conversation_checkpoint: AgentRunCheckpoint | None = None,
        execution_projections: Sequence[PreparedExecutionProjection] = (),
        audit_events: Sequence[ExecutionEventAppend] = (),
        capability_run_id: str | None = None,
        context_write: tuple[ContentArchive, PreparedArchive] | None = None,
        tool_operations: Sequence[ToolOperationRecord] = (),
        include_publication: bool = False,
        authority: "ExecutionAuthority | None" = None,
    ) -> ExecutionTerminalCommitResult:
        """Materialize one volatile turn and its replay-safe outcomes atomically.

        The committing owner can request evidence for its own confirmed write.
        A prior winner or an uncertain commit readback is still a source result,
        not evidence that this caller published that write.
        """
        tool_operations = tuple(tool_operations)
        audit_events = tuple(audit_events)
        execution_projections = tuple(execution_projections)
        archive = self._conversation_run_store
        if type(self._execution) is not ExecutionRepositoryImpl:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        execution = commit.execution
        await self._execution.prepare_content(replace(execution, result=commit.result))
        successful = execution.status is ExecutionStatus.SUCCEEDED
        for candidate in (reservation.execution, execution):
            if (not candidate.conversation or candidate.binding_kind != "agent"
                    or candidate.parent_execution_id is not None
                    or candidate.parent_invocation_id is not None or candidate.requires_task_invocation_capture
                    or candidate.budget_scope_id is not None or candidate.restart_checkpoints
                    or candidate.dependency_hold_ids):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "unsupported_pending_turn_execution_shape"},
                )
        if (execution.status not in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}
                or reservation.budget is not None
                or execution.agent_run_seq not in ({1} if successful else {0, 1})
                or reservation.execution.status is not ExecutionStatus.PENDING_START
                or reservation.execution.agent_run_seq != 0 or reservation.execution.event_seq != 0
                or commit.expected_event_seq != 1 or commit.expected_revision < (2 if successful else 1)
                or commit.operation is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_terminal_candidate_or_predecessor_invalid"},
            )
        if execution.durable_trace != reservation.execution.durable_trace:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_trace_policy_changed"},
            )
        if not execution.durable_trace and execution_projections:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pending_turn_trace_projection_when_disabled"},
            )
        if execution.durable_trace:
            if self._execution_run_store is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            expected_runs = (() if execution.agent_run_seq == 0 else (agent_run_id(
                namespace=self._namespace, tenant_id=self._tenant_id,
                execution_id=execution.execution_id, agent_run_seq=1,
            ),))
            if ((successful or execution_projections)
                    and tuple(projection.run.agent_run_id for projection in execution_projections) != expected_runs):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_turn_projection_agent_run_order_mismatch"},
                )
            for projection in execution_projections:
                if (projection.run.agent_id != execution.agent_id or projection.run.parent_agent_run_id is not None
                        or projection.base_event_offset != 0 or projection.base_checkpoint_offset != 0
                        or projection.base_interaction_offset != 0
                        or not projection.checkpoints and projection.durable_projection_digest != "empty"
                        or projection.producer_generation != commit.producer_generation):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "pending_turn_projection_owner_offsets_or_generation_mismatch"},
                    )
        seal = (_execution_history_seal(
            commit, audit_events=audit_events, projections=execution_projections,
            current_run=None, current_events=(), current_batch=None,
        ) if execution.durable_trace else None)
        stores = [self._execution.state_store, *self._pending_tool_store(tool_operations)]
        if execution.durable_trace:
            stores.extend(self._execution_run_store.transaction_stores)
        if expected_session is None:
            if next_cursor is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "cursor_supplied_without_session"},
                )
            for candidate in (reservation.execution, execution):
                if (candidate.session_id is not None or candidate.conversation_agent_run_id is not None
                        or candidate.previous_execution_id is not None or candidate.fork_base_execution_id is not None
                        or candidate.lineage_kind is not ExecutionLineageKind.RUN
                        or candidate.root_execution_id != candidate.execution_id):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "standalone_terminal_candidate_has_conversation_lineage"},
                    )
            if successful and not execution.durable_trace:
                if (conversation_agent_run is None or conversation_checkpoint is None
                        or conversation_checkpoint.state != "complete"
                        or conversation_checkpoint.pending_request_index is not None
                        or conversation_agent_run.parent_agent_run_id is not None
                        or conversation_agent_run.agent_id != execution.agent_id
                        or conversation_agent_run.agent_run_id != agent_run_id(
                            namespace=self._namespace, tenant_id=self._tenant_id,
                            execution_id=execution.execution_id, agent_run_seq=1,
                        )
                        or any(getattr(conversation_agent_run, name) != getattr(conversation_checkpoint, name)
                               for name in ("agent_run_id", "agent_conversation_id", "agent_id", "parent_agent_run_id"))):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "standalone_terminal_checkpoint_or_agent_run_mismatch"},
                    )
                if archive is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                stores.extend(archive.transaction_stores)
            elif conversation_agent_run is not None or conversation_checkpoint is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "conversation_checkpoint_for_failed_standalone_turn"},
                )
        else:
            if type(self._conversation) is not SessionRepositoryImpl:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            if execution.session_id != expected_session.session_id or expected_session.active_execution_id is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_turn_session_mismatch_or_occupied"},
                )
            if successful:
                if (next_cursor is None or conversation_agent_run is None or conversation_checkpoint is None):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "successful_session_turn_missing_cursor_run_or_checkpoint"},
                    )
                if (type(archive) not in {StateStepArchive, ModelInteractionStateStepArchive}
                        or self._conversation_history is None):
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                if (conversation_checkpoint.state != "complete" or conversation_checkpoint.pending_request_index is not None
                        or conversation_agent_run.parent_agent_run_id is not None
                        or any(getattr(conversation_agent_run, name) != getattr(conversation_checkpoint, name)
                               for name in ("agent_conversation_id", "agent_id", "parent_agent_run_id"))
                        or execution.conversation_agent_run_id != conversation_agent_run.agent_run_id
                        or execution.session_id != expected_session.session_id
                        or expected_session.active_execution_id is not None
                        or next_cursor.history_id != expected_session.history_id
                        or next_cursor.agent_run_id != conversation_agent_run.agent_run_id
                        or conversation_checkpoint.agent_run_id != conversation_agent_run.agent_run_id):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "pending_turn_checkpoint_lineage_or_cursor_mismatch"},
                    )
                stores.extend((self._conversation.state_store, archive.state_store))
            else:
                if any(value is not None for value in (
                    next_cursor, conversation_agent_run, conversation_checkpoint,
                )) or execution.conversation_agent_run_id is not None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "failed_session_turn_contains_checkpoint_or_cursor"},
                    )
                stores.append(self._conversation.state_store)
        if successful and execution_projections and expected_session is not None:
            if execution_projections[0].run != conversation_agent_run:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "session_checkpoint_and_execution_projection_run_differ"},
                )
        stores = tuple(_dedupe_stores(stores))
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        repository = self._execution

        existing = await self.read_pending_turn(
            reservation, expected_session=expected_session, tool_operations=tool_operations,
        )
        if existing is not None:
            if self._capability_writes is not None:
                prefix = await self._capability_writes.prepare_terminal(
                    execution.execution_id, capability_run_id, stores[0].storage_group,
                )
                try:
                    if not await prefix.readback():
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "capability_prefix_not_confirmed_before_pending_turn_write"},
                        )
                    await prefix.settle()
                finally:
                    await prefix.abort()
            return existing
        prepared = None
        history = None
        final_cursor = None
        start = end = 0
        if expected_session is not None and successful:
            assert archive is not None and conversation_agent_run is not None and conversation_checkpoint is not None
            assert next_cursor is not None and self._conversation_history is not None
            _checkpoint, prepared, history = await self._prepare_conversation_checkpoint(
                archive, conversation_agent_run, conversation_checkpoint, next_cursor.history_id,
            )
            if prepared[0].owner_id != next_cursor.history_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "prepared_checkpoint_owner_differs_from_history_cursor"},
                )
            if history is None or history.session_id != expected_session.session_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_turn_history_owner_missing_or_wrong_session"},
                )
            start, end = _timeline_turn_message_range(history, prepared, expected_session.continuation)
            final_cursor = replace(next_cursor, message_count=end)
        elif successful and conversation_agent_run is not None and conversation_checkpoint is not None:
            assert archive is not None
            await archive.prepare_run_registration(conversation_agent_run)
            _checkpoint, prepared = await archive.prepare_conversation_checkpoint(
                conversation_agent_run, conversation_checkpoint,
            )
        execution = replace(execution, recovery=ExecutionRecoveryDetail(
            agent_run_id=(None if execution.agent_run_seq == 0 else agent_run_id(
                namespace=self._namespace, tenant_id=self._tenant_id,
                execution_id=execution.execution_id, agent_run_seq=execution.agent_run_seq,
            )),
        ), history_seal_digest=None if seal is None else seal.seal_digest)
        commit = replace(commit, execution=execution)
        resolved: ExecutionTerminalCommitResult | None = None
        publication_confirmed = False
        candidate_published = False
        capability_prefix = (await self._capability_writes.prepare_terminal(
            execution.execution_id, capability_run_id, stores[0].storage_group,
        ) if self._capability_writes is not None else None)
        if capability_prefix is not None:
            stores = tuple(_dedupe_stores((*stores, *capability_prefix.stores)))

        fresh_record_keys: dict[StateStore, tuple[bytes, ...]] = {}
        if (isinstance(stores[0].storage_group, GroupRecordReader)
                and expected_session is not None and prepared is not None and archive is not None
                and conversation_agent_run is not None
                and isinstance(self._conversation_history, ConversationHistoryRepositoryImpl)):
            entries = [
                (repository.state_store, repository.pending_turn_record_keys(reservation)),
                (self._conversation.state_store, (self._conversation.session_record_key(expected_session.session_id),
                 self._conversation_history.history_record_key(expected_session.history_id))),
                *(await archive.checkpoint_publication_record_keys(conversation_agent_run, prepared[0])).items(),
            ]
            if all(store.storage_group is stores[0].storage_group for store, _keys in entries):
                for store, keys in entries:
                    fresh_record_keys[store] = tuple(dict.fromkeys((*fresh_record_keys.get(store, ()), *keys)))
                stores = tuple(_dedupe_stores((*stores, *fresh_record_keys)))

        async def mutate(group: StateGroupTransaction) -> ExecutionTerminalCommitResult:
            nonlocal final_cursor, candidate_published
            after_image = None
            candidate_published = False
            if context_write is not None:
                content_archive, archive_records = context_write
                await content_archive.store.mutate(lambda tx: content_archive.publish(tx, archive_records))
            if fresh_record_keys and isinstance(group, GroupRecordReader):
                # Mutable owners still use their CAS; immutable records still compare complete bytes.
                await group.get_records(fresh_record_keys)
            execution_transaction = group.transaction(repository.state_store)
            winner = await self._read_pending_turn_in_group(
                group, reservation, expected_session, tool_operations=tool_operations,
            )
            if winner is not None:
                if capability_prefix is not None and not await capability_prefix.readback():
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "pending_turn_capability_prefix_not_confirmed_in_transaction"},
                    )
                return winner
            if expected_session is not None:
                conversation_transaction = group.transaction(self._conversation.state_store)
                current = await self._conversation.get_in_transaction(
                    conversation_transaction, expected_session.session_id, tenant_id=self._tenant_id,
                )
                if current != expected_session:
                    raise AIError(ErrorCode.SESSION_BUSY)
                if successful:
                    assert history is not None and self._conversation_history is not None
                    current_history = await self._conversation_history.get_in_transaction(
                        conversation_transaction, history.history_id, tenant_id=self._tenant_id,
                    )
                    if current_history != history:
                        raise AIError(ErrorCode.STORAGE_CONFLICT)
            final, insertion = await repository.insert_pending_turn_in_transaction(
                execution_transaction, reservation, commit, audit_events=tuple(audit_events), authority=authority,
            )
            if seal is not None:
                await self._execution_run_store.execution_history_heads(expected_runs)
                for run_id in expected_runs:
                    if await self._execution_run_store.get_agent_run(agent_run_id=run_id) is not None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "pending_turn_agent_run_already_exists_before_projection"},
                        )
                for projection in execution_projections:
                    await self._execution_run_store.sync_projection_in_transaction(
                        group.transaction(self._execution_run_store.state_store), projection.run,
                        events=projection.events, checkpoints=projection.checkpoints,
                        interactions=projection.interactions, observation=projection.observation,
                        producer_generation=projection.producer_generation,
                        archive=projection.archive, execution_id=execution.execution_id,
                        execution_guard=(insertion.execution, insertion.record),
                        inserted_terminal=insertion,
                    )
                    if not await self._execution_run_store.verify_execution_projection_head(projection):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "pending_turn_projection_head_not_confirmed"},
                        )
                await repository.put_history_seal_in_transaction(execution_transaction, seal)
            if expected_session is not None:
                if successful:
                    assert archive is not None and conversation_agent_run is not None and prepared is not None
                    assert final_cursor is not None
                    sequence = await archive.materialize_checkpoint_in_transaction(
                        group.transaction(archive.state_store), conversation_agent_run, prepared[0],
                    )
                    final_cursor = self._pin_conversation_cursor(final_cursor, prepared[0], sequence)
                final_session, turn_commit = await self._conversation.commit_pending_turn_in_transaction(
                    conversation_transaction, expected=expected_session, execution_id=execution.execution_id,
                    next_cursor=final_cursor, start_message_index=start, end_message_index=end,
                    successful=successful,
                )
                if include_publication:
                    messages = (prepared.session_turn_messages(turn_commit,
                                inherited_message_count=history.inherited_message_count)
                                if prepared is not None and history is not None else
                                () if turn_commit.start_message_index == turn_commit.end_message_index else None)
                    if messages is not None:
                        after_image = SessionTurnAfterImage(
                            turn_commit, final_session.owner_principal_id, final_session.revision,
                            messages, commit.result.output,
                        )
            elif prepared is not None:
                assert archive is not None and conversation_agent_run is not None
                await archive.materialize_checkpoint_in_transaction(
                    group.transaction(archive.state_store), conversation_agent_run, prepared[0],
                )
            await self._materialize_pending_tools(
                final.execution, tool_operations, read_only=False, terminal=True,
                transaction=group.transaction(self._tools.state_store) if tool_operations else None,
            )
            if capability_prefix is not None:
                await capability_prefix.apply(group)
            candidate_published = True
            if not include_publication:
                return final
            return ExecutionTerminalPublication(
                final.execution, final.result,
                observed=Observed(final.execution, insertion.record.storage_revision),
                session_released=expected_session is not None, history_seal=seal, turn_after_image=after_image,
            )

        async def operation() -> object:
            nonlocal resolved, publication_confirmed
            resolved = await stores[0].storage_group.mutate(stores, mutate)
            publication_confirmed = candidate_published
            return resolved

        async def readback() -> CommitObservation[object]:
            nonlocal resolved
            try:
                resolved = await self.read_pending_turn(
                    reservation, expected_session=expected_session, tool_operations=tool_operations,
                )
            except AIError as error:
                if error.code is ErrorCode.IDEMPOTENCY_CONFLICT:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED, error=error)
                raise
            if resolved is not None and capability_prefix is not None and not await capability_prefix.readback():
                return CommitObservation(
                    DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                    error=AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "pending_turn_readback_capability_prefix_not_confirmed"},
                    ),
                )
            return CommitObservation(
                DurableCommitState.COMMITTED if resolved is not None else DurableCommitState.NOT_COMMITTED,
                value=resolved,
            )

        try:
            outcome = await run_durable_commit(operation, readback, background_tasks=self._background_tasks)
            if outcome.state is DurableCommitState.COMMITTED:
                assert resolved is not None
                if capability_prefix is not None:
                    await capability_prefix.settle()
                if publication_confirmed and final_cursor is not None and prepared is not None:
                    await self._confirm_conversation_context(archive, final_cursor, prepared[0])
                if outcome.cancelled:
                    raise asyncio.CancelledError
                return resolved
            if outcome.state is DurableCommitState.NOT_COMMITTED:
                if outcome.error is not None:
                    raise outcome.error
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if outcome.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "pending_turn_terminal_commit_partially_visible"},
                ) from outcome.error
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "pending_turn_commit"}) from outcome.error
        finally:
            if capability_prefix is not None:
                await capability_prefix.abort()

    @staticmethod
    def _pin_conversation_cursor(
        cursor: ConversationCursor, prepared: PreparedAgentRunCheckpoint, sequence: int,
    ) -> ConversationCursor:
        return replace(cursor, checkpoint_sequence=sequence, projection_digest=prepared.stored.projection_digest)

    async def _readback_conversation_cursor(
        self, archive: StateStepArchive, cursor: ConversationCursor, prepared: PreparedAgentRunCheckpoint,
    ) -> ConversationCursor:
        sequence = await archive.latest_checkpoint_sequence(agent_run_id=cursor.agent_run_id)
        stored = await archive.checkpoint_at_sequence(
            agent_run_id=cursor.agent_run_id, checkpoint_sequence=sequence,
        )
        if stored != prepared.stored:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pinned_conversation_cursor_checkpoint_differs"},
            )
        return self._pin_conversation_cursor(cursor, prepared, sequence)

    async def _confirm_conversation_context(
        self, archive: StateStepArchive, cursor: ConversationCursor, prepared: PreparedAgentRunCheckpoint,
        *, archive_records: PreparedArchive | None = None,
    ) -> None:
        if cursor.history_id is None or cursor.message_count is None or cursor.checkpoint_sequence is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_cursor_missing_history_message_or_checkpoint_position"},
            )
        await archive.confirm_session_context(
            checkpoint_sequence=cursor.checkpoint_sequence, prepared=prepared, archive_records=archive_records,
        )

    @sql_observation_phase("persistence.terminal.checkpoint_prepare")
    async def _prepare_conversation_checkpoint(
        self,
        owner: StateStepArchive,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
        history_id: str,
        *,
        archive: PreparedArchive | None = None,
    ) -> tuple[AgentRunCheckpoint, PreparedAgentRunCheckpointBatch, ConversationHistoryRecord | None]:
        await owner.prepare_run_registration(run)
        history_owner = self._conversation_history
        if history_owner is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_checkpoint_history_owner_missing"},
            )
        preparation_keys = None
        if (type(history_owner) is ConversationHistoryRepositoryImpl
                and history_owner.namespace == self._namespace and history_owner.tenant_id == self._tenant_id
                and history_owner.state_store is self._conversation.state_store
                and history_owner.state_store is owner.state_store):
            preparation_keys = await owner.conversation_preparation_record_keys(run, checkpoint)
        if preparation_keys is None:
            relocated, prepared = await owner.prepare_conversation_checkpoint(run, checkpoint, archive=archive)
            history = await history_owner.get(history_id, tenant_id=self._tenant_id)
        else:
            requests = dict(preparation_keys)
            requests[history_owner.state_store] = tuple(dict.fromkeys((
                *requests.get(history_owner.state_store, ()), history_owner.history_record_key(history_id),
            )))

            async def capture_preparation(group: StateGroupTransaction):
                if not isinstance(group, GroupRecordReader):
                    raise AIError(
                        ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                        safe_details={"phase": "runtime_state_commands", "reason": "group_record_reader_required_for_capture"},
                    )
                captured = await group.get_records(requests)
                descriptor = await history_owner.get_in_transaction(
                    group.transaction(history_owner.state_store), history_id, tenant_id=self._tenant_id,
                )
                observed = {store: {key: captured[store].get(key) for key in keys}
                            for store, keys in preparation_keys.items()}
                return descriptor, observed

            history, observed_records = await owner.state_store.storage_group.read_many(
                tuple(requests), capture_preparation,
            )
            relocated, prepared = await owner.prepare_conversation_checkpoint(
                run, checkpoint, archive=archive, observed_records=observed_records,
            )
        return relocated, prepared, history

    def _native_terminal_text(
        self, output: StoredPayload | None, checkpoints: Sequence[PreparedAgentRunCheckpoint],
    ) -> NativeTextReference | None:
        """Select one exact output part from this terminal publication's final response."""
        if (output is None or output.kind != "inline" or output.encoding != "json" or not checkpoints):
            return None
        prepared = checkpoints[-1]
        messages = prepared.context_messages
        if not messages or len(prepared.projection.items) != 1:
            return None
        block = prepared.projection.items[0]
        if not isinstance(block, ArchivedContextBlock) or not isinstance(block.root, NativeMessageRoot):
            return None
        return self._native_terminal_output_reference(output, block.root, messages)

    def _native_terminal_output_reference(
        self, output: StoredPayload, root: NativeMessageRoot, messages: Sequence[ModelMessage],
    ) -> NativeTextReference | None:
        opened = self._execution.state_store.storage_group.opened_archive
        if (output.kind != "inline" or output.encoding != "json" or root.count != len(messages)
                or opened is None or root.group_id != opened[0]
                or root.store_key != native_store_key(self._namespace, self._tenant_id)):
            return None
        return select_native_text_reference(output, root, messages)

    async def _commit_canonical_graph_terminal(
        self, commit: ExecutionTerminalCommit, *, expected_execution: ExecutionRecord,
        turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int, turn_no: int,
        transcript: Sequence[ModelMessage] | None = None,
        binding_refs: tuple[tuple[int, int | None], ...] = (),
        output_ref: tuple[int, int] | None = None,
        pending_events: Sequence[ExecutionEventAppend] = (),
        start_identity: IdempotencyRecord | None = None,
        _graph_trace_plan: ExecutionTerminalSealPlan | None = None,
        _graph_trace_suffix: NativeMessageRoot | None = None,
        _graph_trace_messages: Sequence[ModelMessage] = (),
        _native_step_suffix: "tuple[NativeMessageRoot, Sequence[ModelMessage]] | None" = None,
        _graph_step_checkpoint: "tuple[SqlStepStore, str, str, str | None, int] | None" = None,
        _cold_graph_task: "tuple[TaskRepositoryImpl, TaskLease | _TaskGraphCancelOwner] | None" = None,
    ) -> ExecutionTerminalCommitResult:
        """Finalize the exact attached Graph and session owner together."""
        from sqlalchemy import select

        initial, terminal = expected_execution, commit.execution
        if (type(self._execution) is not ExecutionRepositoryImpl
                or turns._scope != state_store_key(self._namespace, self._tenant_id, "regenerable-session")
                or any(value.execution_id != key.turn_id or value.root_execution_id != key.turn_id
                       or value.session_id is not None or value.parent_execution_id is not None
                       or value.parent_invocation_id is not None or value.binding_kind != "agent"
                       or not value.requires_task_invocation_capture for value in (initial, terminal))
                or commit.producer_generation != initial.producer_generation
                or commit.expected_revision != initial.revision
                or commit.expected_event_seq != initial.event_seq):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (initial.restart_checkpoints != terminal.restart_checkpoints
                or initial.restart_checkpoints != (_graph_step_checkpoint is not None)
                or terminal.durable_trace != initial.durable_trace
                or (terminal.durable_trace != (_graph_trace_plan is not None) and _cold_graph_task is None)):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        state: "TerminalState"
        result: "JsonValue"
        if terminal.status is ExecutionStatus.SUCCEEDED:
            state, result = "succeeded", None
            if ((transcript is None and _graph_trace_suffix is None and _native_step_suffix is None)
                    or commit.result.output is None):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "successful_graph_terminal_missing_output_or_transcript"},
                )
        elif terminal.status is ExecutionStatus.CANCELLED:
            if initial.status is not ExecutionStatus.CANCELLING:
                raise AIError(ErrorCode.EXECUTION_RESULT_CONFLICT)
            state, result = "cancelled", {"error_code": ErrorCode.EXECUTION_CANCELLED.value}
        elif terminal.status is ExecutionStatus.FAILED and terminal.error_code is not None:
            state, result = "failed", {"error_code": terminal.error_code}
        else:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "graph_terminal_status_or_failure_code_invalid"},
            )
        if state != "succeeded" and commit.result.output is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "unsuccessful_graph_terminal_contains_output"},
            )

        if _native_step_suffix is not None and (
            state != "succeeded" or initial.durable_trace or _graph_trace_plan is not None
            or _graph_trace_suffix is not None or _graph_trace_messages
            or _graph_step_checkpoint is None or _cold_graph_task is not None
            or transcript is not None or binding_refs or commit.producer_generation is None
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        cold_stores = ()
        if _cold_graph_task is not None:
            if (state != "cancelled" or generation < 2 or _graph_trace_plan is not None
                    or _graph_trace_suffix is not None or _graph_trace_messages or pending_events
                    or initial.producer_generation < 1 or not initial.producer_claim_id
                    or terminal.producer_generation != initial.producer_generation
                    or terminal.producer_claim_id != initial.producer_claim_id
                    or initial.recovery_state in {ExecutionRecoveryState.HANDOFF, ExecutionRecoveryState.WAITING}
                    or (initial.recovery is not None and initial.recovery.pending_tools is not None)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            task_repository, task_lease = _cold_graph_task
            cold_stores = self.graph_authority.launch_stores(
                key.turn_id, (turns, key, generation, task_repository, task_lease),
            )

        cold_tools = None
        if _graph_step_checkpoint is not None:
            from ._step_store import SqlStepStore

            step_store, step_run, step_conversation, replay_key, prefix_count = _graph_step_checkpoint
            if (type(step_store) is not SqlStepStore
                    or (_cold_graph_task is not None and (state != "cancelled" or replay_key is not None or prefix_count != 0))
                    or (replay_key is None and state == "succeeded")
                    or (replay_key is not None and not replay_key)
                    or (state == "succeeded") != (_graph_trace_suffix is not None or _native_step_suffix is not None)
                    or (state != "succeeded" and initial.recovery is not None and (
                        initial.recovery.pending_tools is not None
                        or initial.recovery_state in {ExecutionRecoveryState.WAITING, ExecutionRecoveryState.HANDOFF}
                    ))
                    or type(prefix_count) is not int or prefix_count < 0
                    or initial.native_step_source is None or initial.native_step_source != step_store.backup_source
                    or terminal.native_step_source != initial.native_step_source or initial.agent_run_seq < 1
                    or step_run != agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                                                execution_id=key.turn_id, agent_run_seq=initial.agent_run_seq)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            turns._require_checkpoint_store(step_store)
            if _cold_graph_task is not None:
                cold_tools = self.graph_authority.cold_step_store(initial, turns, step_store, step_run, _cold_graph_task[1])
                cold_stores = (*cold_stores, cold_tools.state_store)

        binding = turns._transcript_write_binding
        execution_store = self._execution.state_store
        if binding is None or not _same_group((execution_store, binding[0])):
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        run_store = self._execution_run_store
        trace_archive = trace_content = trace_suffix = seal = None
        projections = ()
        if _cold_graph_task is not None and initial.durable_trace:
            if run_store is None or not _same_group((execution_store, *run_store.transaction_stores)):
                raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
            cold_stores = (*cold_stores, *run_store.transaction_stores)
        if _graph_trace_plan is not None:
            plan = _graph_trace_plan
            allowed_runs = {
                agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                             execution_id=key.turn_id, agent_run_seq=sequence)
                for sequence in range(1, initial.agent_run_seq + 1)
            }
            tokens = dict(plan.seal_tokens)
            projections = plan.projections
            projection_ids = {value.run.agent_run_id for value in projections}
            if (plan.execution_id != key.turn_id or plan.binding_digest != initial.binding_digest
                    or initial.binding_digest != terminal.binding_digest
                    or len(tokens) != len(plan.seal_tokens) or not tokens.keys() <= allowed_runs
                    or any(not token or token != plan.terminal_attempt_token for token in tokens.values())
                    or len(projection_ids) != len(projections) or not projection_ids <= tokens.keys()
                    or any(value.producer_generation != commit.producer_generation for value in projections)
                    or (projections and commit.producer_generation is None)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            if run_store is None or not _same_group((execution_store, *run_store.transaction_stores)):
                raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
            trace_archive = await run_store.transcript_repository.content_archive(create=True)
            if (trace_archive.store.storage_group is not execution_store.storage_group
                    or trace_archive.content_scope != archive_content_scope(self._namespace, self._tenant_id)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            trace_content = _copy_archive_union(tuple(
                content for projection in projections for content in (
                    projection.archive,
                    *(checkpoint.archive for checkpoint in projection.checkpoints),
                    *((projection.observation.archive,) if projection.observation is not None else ()),
                )
            ))
            if state == "succeeded":
                if (_graph_trace_suffix is None or not _graph_trace_messages
                        or transcript is not None or binding_refs or not projections):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "graph_trace_only_terminal_projection_inconsistent"},
                    )
                trace_suffix = (trace_archive, trace_content, _graph_trace_suffix)
            seal = _execution_history_seal(
                commit, audit_events=pending_events, projections=projections,
                current_run=None, current_events=(), current_batch=None,
            )
            commit = replace(commit, execution=replace(terminal, history_seal_digest=seal.seal_digest))
            projections = tuple(replace(
                projection, archive=PreparedArchive(),
                checkpoints=tuple(replace(item, archive=PreparedArchive()) for item in projection.checkpoints),
                observation=(None if projection.observation is None else
                             replace(projection.observation, archive=PreparedArchive())),
            ) for projection in projections)
        if trace_suffix is None and (_graph_trace_suffix is not None or _graph_trace_messages):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "graph_trace_messages_require_trace_suffix"},
            )
        native_suffix = None
        native_messages: Sequence[ModelMessage] = ()
        if _native_step_suffix is not None:
            root, native_messages = _native_step_suffix
            archive = await binding[1](create=True)
            native_suffix = (archive, PreparedArchive(), root)
        raw_source = trace_suffix or native_suffix
        graph_messages = native_messages if native_suffix is not None else _graph_trace_messages
        prepared = await turns._prepare_finish(
            key, generation=generation, turn_no=turn_no, state=state, result=result,
            transcript=transcript, binding_refs=binding_refs, output_ref=output_ref,
            _graph_trace_suffix=raw_source, _graph_step_source=native_suffix is not None,
            _graph_terminal_message=graph_messages[-1] if graph_messages else None,
        )
        result_source = None
        if prepared.transcript is not None:
            source_messages = (
                (_graph_trace_messages if native_suffix is None else native_messages)
                if raw_source is not None else transcript
            )
            assert source_messages is not None and commit.result.output is not None
            archive, content, root = prepared.transcript
            if archive.content_scope != archive_content_scope(self._namespace, self._tenant_id):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            result_source = self._native_terminal_output_reference(commit.result.output, root, source_messages)
            if result_source is None:
                raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
            await self._execution.prepare_terminal_content(commit, content, result_source=result_source)
        elif trace_content is not None:
            await self._execution.prepare_terminal_content(commit, trace_content)
        else:
            await self._execution.prepare_content(terminal)

        row = turns._turns
        relationship = select(row.c.turn_id).filter_by(
            **turns._turn_values(key), generation=generation, turn_no=turn_no,
            state="cancelling" if state == "cancelled" else "accepted",
        ).where(row.c.request_json["graph_execution"].as_string() == key.turn_id)

        attempted: ExecutionTerminalWriteReceipt | None = None

        async def mutate(group: StateGroupTransaction) -> ExecutionTerminalCommitResult:
            nonlocal attempted, seal
            async def require_attached(session):
                if await session.scalar(relationship) is None:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

            await group.transaction(binding[0]).run_sql(turns._context, require_attached)
            execution_tx = group.transaction(execution_store)
            guard = None
            if (seal is not None or _cold_graph_task is not None or _graph_step_checkpoint is not None
                ) and commit.producer_generation is not None:
                guard = await self._execution.require_execution_producer_in_transaction(
                    execution_tx, key.turn_id, expected_producer_generation=commit.producer_generation,
                )
            effective = await self._effective_terminal_commit(
                execution_tx, commit, expected_execution=initial, start_identity=start_identity,
            )
            if _graph_step_checkpoint is not None:
                async def check_step(session):
                    assert replay_key is not None
                    return await step_store._capture_complete_turn_checkpoint_root(
                        session, run_id=step_run, conversation_id=step_conversation, replay_key=replay_key,
                    )

                checkpoint_root = (None if replay_key is None else
                    await group.transaction(binding[0]).run_sql(turns._context, check_step))
                if state == "succeeded":
                    assert checkpoint_root is not None
                    suffix = _graph_trace_suffix if native_suffix is None else native_suffix[2]
                    if suffix is None or checkpoint_root.count != prefix_count + suffix.count:
                        raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
                    exact_suffix = checkpoint_root.slice(prefix_count, checkpoint_root.count)
                    if native_suffix is not None and exact_suffix != suffix:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    if native_suffix is None:
                        await step_store._require_same_native_message_occurrences(execution_tx, exact_suffix, suffix)
                    # Its official checkpoint already owns these exact physical
                    # roots. Trace and Session may stage owner edges, not resave
                    # the body; leave other interaction/payload roots untouched.
                    if trace_content is not None:
                        backing = {(part.first, part.count) for part in checkpoint_root.slices}
                        published = tuple(sequence for sequence in trace_content.native_messages if sequence.slices
                            and all((part.first, part.count) in backing for part in sequence.slices))
                        for sequence in published:
                            trace_content.native_messages.pop(sequence)
                            trace_content.native_publishers.pop(sequence, None)
                if cold_tools is not None:
                    await self.graph_authority.require_cold_cancelled_step(
                        group, key.turn_id, tools=cold_tools, native=step_store, run_id=step_run,
                        conversation_id=step_conversation,
                    )
                elif state != "succeeded":
                    from ..steps import NativeLifecycleEvent

                    # A complete checkpoint alone can predate a failed run. Match
                    # the actual owned terminal marker, never an interrupted draft.
                    event_key = (step_run, NativeLifecycleEvent.source_key())
                    sources = await step_store.read_fixed_events((event_key,), transaction=execution_tx)
                    marker = sources.get(event_key)
                    if (not isinstance(marker, NativeLifecycleEvent) or marker.outcome != state
                            or marker.conversation_id != step_conversation):
                        raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
            if not await turns._finish_in_group(group, prepared):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if _cold_graph_task is not None:
                task_repository, task_lease = _cold_graph_task
                await self.graph_authority.guard_cold_task(group, task_repository, task_lease, execution_id=key.turn_id)
                if initial.durable_trace:
                    assert run_store is not None
                    # The original producer generation was revoked by the takeover.
                    # Read existing durable heads with that Execution fenced; no
                    # staged/provider messages or new run registration is needed.
                    candidates = tuple(sorted(
                        agent_run_id(namespace=self._namespace, tenant_id=self._tenant_id,
                                     execution_id=key.turn_id, agent_run_seq=sequence)
                        for sequence in range(1, initial.agent_run_seq + 1)
                    ))
                    existing = tuple([
                        run_id for run_id in candidates if await run_store.get_agent_run(agent_run_id=run_id) is not None
                    ])
                    heads = await run_store.execution_history_heads(candidates)
                    for run_id in set(candidates).difference(existing):
                        head = heads[run_id]
                        if (head.event_count or head.checkpoint_count or head.transcript_message_count
                                or head.interaction_count or head.projection_digest != "empty"):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "graph_terminal_new_projection_head_not_empty"},
                            )
                    seal = ExecutionHistorySealRecord(
                        key.turn_id, tuple(heads[run_id] for run_id in existing), effective.expected_event_seq + 1,
                    )
                    effective = replace(effective, execution=replace(effective.execution, history_seal_digest=seal.seal_digest))
            elif seal is not None:
                assert run_store is not None and trace_archive is not None and trace_content is not None
                await run_store.transcript_repository.publish_archive(trace_content)
                trace_tx = group.transaction(run_store.state_store)
                for projection in projections:
                    await run_store.sync_projection_in_transaction(
                        trace_tx, projection.run, events=projection.events, checkpoints=projection.checkpoints,
                        interactions=projection.interactions, observation=projection.observation,
                        producer_generation=projection.producer_generation, execution_id=key.turn_id,
                        execution_guard=guard,
                    )
                await run_store.transcript_repository.publish_native_archive(trace_tx, trace_content, owner_written=True)
                for projection in projections:
                    await run_store.share_published_content(
                        projection.run, execution_id=key.turn_id, checkpoints=projection.checkpoints,
                        observation=projection.observation, archive=trace_content,
                    )
            if seal is not None:
                await self._execution.put_history_seal_in_transaction(execution_tx, seal)
            committed = await self._execution.commit_terminal_in_transaction(
                execution_tx, effective, pending_events=pending_events, result_source=result_source,
            )

            if not isinstance(committed, ExecutionTerminalWriteReceipt):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "graph_terminal_write_receipt_type_mismatch"},
                )
            if seal is None:
                attempted = committed
                return committed
            observed = await self._execution.confirm_terminal_write_in_transaction(execution_tx, committed)
            if observed is None or observed.value != committed.execution:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "graph_terminal_execution_readback_differs"},
                )
            attempted = ExecutionTerminalPublication(
                committed.execution, committed.result, observed=observed, session_released=True, history_seal=seal,
            )
            return attempted

        trace_stores = () if trace_archive is None or run_store is None else (*run_store.transaction_stores, trace_archive.store)
        stores = _dedupe_stores((execution_store, *prepared.stores, *trace_stores, *cold_stores))
        try:
            return await execution_store.storage_group.mutate(stores, mutate)
        except AIError as error:
            # Only a completed transaction body can supply the exact attempted
            # owner receipt. An unknown ACK is never permission to retry.
            if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN or attempted is None:
                raise

        receipt = attempted
        _, predicate, occupied = self.graph_authority.turn_owner(turns, key, generation)
        outcome = select(row.c.state, row.c.result_json, row.c.lease_until, occupied).where(
            *predicate, row.c.turn_no == turn_no,
        )
        expected_result = prepared.result

        async def observe(group: StateGroupTransaction) -> ExecutionTerminalCommitResult | None:
            async def read_turn(session):
                return (await session.execute(outcome)).one_or_none()

            actual = await group.transaction(binding[0]).run_sql(turns._context, read_turn)
            if actual is None:
                return None
            actual_state, result_json, lease, active = actual
            if actual_state != state or lease is not None or active:
                return None
            if isinstance(result_json, dict) and "usage" in result_json and isinstance(expected_result, dict):
                expected = {**expected_result, "usage": asdict(receipt.result.usage)}
            else:
                expected = expected_result
            if result_json != expected:
                return None
            execution_tx = group.transaction(execution_store)
            observed = await self._execution.get_observed_in_transaction(
                execution_tx, key.turn_id, tenant_id=self._tenant_id,
            )
            if observed is None or not _same_execution_except_hold_metadata(observed.value, receipt.execution):
                return None
            if seal is not None and await self._execution._get_history_seal_in_transaction(
                execution_tx, key.turn_id,
            ) != seal:
                return None
            return replace(receipt, execution=observed.value, observed=observed)

        try:
            confirmed = await execution_store.storage_group.read_many(stores, observe)
        except Exception as readback_error:
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "graph_terminal_readback", "reason": "readback_failed"}) from readback_error
        if confirmed is None:
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "graph_terminal_readback", "reason": "expected_receipt_not_observed"})
        return confirmed

    async def _prepare_terminal_checkpoint_archives(
        self, *, conversation: TerminalConversationWrite, trace: TerminalTraceWrite,
        turn_fence: SourceTurnWriteFence | None,
    ) -> _TerminalArchivePreparation:
        session_id = conversation.session_id
        expected_cursor = conversation.expected_cursor
        next_cursor = conversation.next_cursor
        conversation_agent_run = conversation.run
        conversation_checkpoint = conversation.checkpoint
        conversation_message_range = conversation.message_range
        execution_run = trace.run
        execution_checkpoints = trace.checkpoints
        execution_projections = trace.projections
        stores = [self._execution.state_store]
        if session_id is not None:
            self._require_conversation()
            stores.append(self._conversation.state_store)
        if execution_run is not None:
            if self._execution_run_store is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_run_store_missing"},
                )
            stores.extend(self._execution_run_store.transaction_stores)
        if conversation_agent_run is not None or conversation_checkpoint is not None:
            if self._conversation_run_store is None or conversation_agent_run is None or conversation_checkpoint is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_store_run_or_checkpoint_missing"},
                )
            stores.extend(self._conversation_run_store.transaction_stores)
        if turn_fence is not None:
            stores = list(_dedupe_stores((*stores, turn_fence.store)))
            if not _same_group(stores):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH,
                              "A source-owned terminal commit cannot publish across SQL groups")
        terminal_archives = tuple(
            archive for archive, participates in (
                (self._execution_run_store, execution_run is not None and bool(execution_projections or execution_checkpoints)),
                (self._conversation_run_store, conversation_agent_run is not None),
            ) if participates and archive is not None
        )
        shared_archive = None
        execution_archive_scope = archive_content_scope(self._namespace, self._tenant_id)
        shared_execution_scope = False
        if _same_group(stores) and terminal_archives:
            roots = tuple([
                (await archive.transcript_repository.content_archive(create=True)).empty_root()
                for archive in terminal_archives
            ])
            same_content_scope = all(root == roots[0] for root in roots)
            shared_execution_scope = same_content_scope and roots[0].content_scope == execution_archive_scope
            shared_archive = _copy_archive_union(tuple(
                archive for projection in execution_projections
                for archive in (
                    projection.archive,
                    *(checkpoint.archive for checkpoint in projection.checkpoints),
                    *((projection.observation.archive,) if projection.observation is not None else ()),
                )
            )) if same_content_scope else None
        prepared_conversation = ()
        timeline_history = None
        if (
            self._conversation_run_store is not None
            and conversation_agent_run is not None
            and conversation_checkpoint is not None
        ):
            await self._conversation_run_store.prepare_run_registration(conversation_agent_run)
            if session_id is None:
                conversation_checkpoint, prepared_conversation = await self._conversation_run_store.prepare_conversation_checkpoint(
                    conversation_agent_run, conversation_checkpoint, archive=shared_archive,
                )
            else:
                if next_cursor is None or next_cursor.history_id is None or self._conversation_history is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_cursor_or_history_store_missing"},
                    )
                conversation_checkpoint, prepared_conversation, timeline_history = await self._prepare_conversation_checkpoint(
                    self._conversation_run_store, conversation_agent_run, conversation_checkpoint,
                    next_cursor.history_id, archive=shared_archive,
                )
        timeline_range: tuple[int, int] | None = conversation_message_range
        if prepared_conversation and session_id is not None:
            if (session_id is None or next_cursor is None or timeline_history is None
                    or timeline_history.session_id != session_id):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "timeline_terminal_history_missing_or_wrong_session"},
                )
            timeline_range = _timeline_turn_message_range(
                timeline_history,
                prepared_conversation,
                expected_cursor,
            )
            next_cursor = replace(
                next_cursor,
                message_count=timeline_range[1],
            )

        prepared_execution: PreparedAgentRunCheckpointBatch | tuple[()] = ()
        if self._execution_run_store is not None and execution_run is not None:
            await self._execution_run_store.prepare_run_registration(execution_run)
        if (
            not execution_projections
            and self._execution_run_store is not None
            and execution_run is not None
            and execution_checkpoints
        ):
            prepared_execution = await self._execution_run_store.prepare_checkpoints(
                execution_run,
                execution_checkpoints,
                archive=shared_archive,
            )
        return _TerminalArchivePreparation(
            stores=stores,
            terminal_archives=terminal_archives,
            shared_archive=shared_archive,
            execution_archive_scope=execution_archive_scope,
            shared_execution_scope=shared_execution_scope,
            conversation_checkpoint=conversation_checkpoint,
            prepared_conversation=prepared_conversation,
            timeline_history=timeline_history,
            timeline_range=timeline_range,
            next_cursor=next_cursor,
            prepared_execution=prepared_execution,
        )

    @sql_observation_phase("persistence.terminal.durable_commit")
    async def commit_terminal_checkpoint(
        self,
        commit: ExecutionTerminalCommit,
        *,
        expected_execution: ExecutionRecord | None = None,
        start_identity: IdempotencyRecord | None = None,
        capability_run_id: str | None = None,
        conversation: TerminalConversationWrite = TerminalConversationWrite(),
        trace: TerminalTraceWrite = TerminalTraceWrite(),
        audit_events: Sequence[ExecutionEventAppend] = (),
        background_tasks: "set[asyncio.Task[object]] | None" = None,
        turn_fence: SourceTurnWriteFence | None = None,
    ) -> ExecutionTerminalCommitResult:
        session_turn = conversation.session_turn
        session_id = conversation.session_id
        expected_cursor = conversation.expected_cursor
        conversation_agent_run = conversation.run
        conversation_checkpoint = conversation.checkpoint
        execution_run = trace.run
        execution_events = trace.events
        execution_checkpoints = trace.checkpoints
        execution_projections = trace.projections
        if expected_execution is not None and (
            expected_execution.execution_id != commit.execution.execution_id
            or expected_execution.revision != commit.expected_revision
            or expected_execution.event_seq != commit.expected_event_seq
        ):
            raise AIError(ErrorCode.EXECUTION_RESULT_CONFLICT)
        if isinstance(self._execution, ExecutionRepositoryImpl):
            await self._execution.prepare_content(replace(commit.execution, result=commit.result))
        publish_turn = session_id is not None and commit.execution.conversation
        if not commit.execution.durable_trace and (
            execution_run is not None or execution_events or execution_checkpoints or execution_projections
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_trace_content_supplied_when_trace_disabled"},
            )
        if execution_projections and (
            self._execution_run_store is None or execution_run is None
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_execution_projection_missing_run_or_store"},
            )
        if (conversation_agent_run is None) != (conversation_checkpoint is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_run_and_checkpoint_must_be_paired"},
            )
        if conversation_agent_run is not None and not commit.execution.conversation:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_checkpoint_supplied_for_non_conversation"},
            )
        _logger.debug(
            "terminal checkpoint requested: execution=%s session=%s recovery=%s",
            commit.execution.execution_id,
            session_id,
            commit.execution.recovery is not None,
        )
        owner_tasks = (
            self._background_tasks
            if background_tasks is None
            else background_tasks
        )
        archive_preparation = await self._prepare_terminal_checkpoint_archives(
            conversation=conversation, trace=trace, turn_fence=turn_fence,
        )
        (
            stores,
            terminal_archives,
            shared_archive,
            execution_archive_scope,
            shared_execution_scope,
            conversation_checkpoint,
            prepared_conversation,
            timeline_history,
            timeline_range,
            next_cursor,
            prepared_execution,
        ) = archive_preparation
        seal = _execution_history_seal(
            commit,
            audit_events=audit_events,
            projections=execution_projections,
            current_run=execution_run,
            current_events=execution_events,
            current_batch=(
                prepared_execution
                if isinstance(prepared_execution, PreparedAgentRunCheckpointBatch)
                else None
            ),
        ) if commit.execution.durable_trace else None
        commit = replace(commit, execution=replace(
            commit.execution, history_seal_digest=None if seal is None else seal.seal_digest,
        ))
        effective_commit = commit
        if not _same_group(stores):
            return await self._commit_split_terminal_checkpoint(
                commit, expected_execution=expected_execution, start_identity=start_identity,
                capability_run_id=capability_run_id, conversation=conversation, trace=trace,
                archive_preparation=archive_preparation, audit_events=audit_events,
                owner_tasks=owner_tasks, seal=seal, publish_turn=publish_turn,
            )
        del archive_preparation
        terminal_projections = execution_projections
        if shared_archive is not None:
            shared_archive = _copy_archive_union((
                shared_archive,
                *(checkpoint.archive for batch in (
                    prepared_conversation, prepared_execution,
                ) for checkpoint in batch),
            ))
            if prepared_conversation:
                prepared_conversation = replace(prepared_conversation, checkpoints=tuple(
                    replace(checkpoint, archive=PreparedArchive()) for checkpoint in prepared_conversation
                ))
            if prepared_execution:
                prepared_execution = replace(prepared_execution, checkpoints=tuple(
                    replace(checkpoint, archive=PreparedArchive()) for checkpoint in prepared_execution
                ))
            terminal_projections = tuple(replace(
                projection,
                archive=PreparedArchive(),
                checkpoints=tuple(replace(checkpoint, archive=PreparedArchive())
                                  for checkpoint in projection.checkpoints),
                observation=(None if projection.observation is None else
                             replace(projection.observation, archive=PreparedArchive())),
            ) for projection in execution_projections)
        result_source = None
        if type(self._execution) is ExecutionRepositoryImpl:
            for checkpoints in (tuple(prepared_conversation), tuple(prepared_execution),
                    tuple(checkpoint for projection in terminal_projections for checkpoint in projection.checkpoints)):
                result_source = self._native_terminal_text(commit.result.output, checkpoints)
                if result_source is not None:
                    break
            if shared_archive is not None and shared_execution_scope:
                await self._execution.prepare_terminal_content(commit, shared_archive, result_source=result_source)
            elif self._execution_run_store is not None and (prepared_execution or terminal_projections):
                content = await self._execution_run_store.transcript_repository.content_archive(create=True)
                if content.content_scope == execution_archive_scope:
                    if prepared_execution:
                        checkpoint = prepared_execution[0]
                        bundle = _copy_archive_union((checkpoint.archive,))
                        await self._execution.prepare_terminal_content(commit, bundle, result_source=result_source)
                        prepared_execution = replace(prepared_execution, checkpoints=(
                            replace(checkpoint, archive=bundle), *prepared_execution.checkpoints[1:],
                        ))
                    else:
                        projection = terminal_projections[0]
                        bundle = _copy_archive_union((projection.archive,))
                        await self._execution.prepare_terminal_content(commit, bundle, result_source=result_source)
                        terminal_projections = (replace(projection, archive=bundle), *terminal_projections[1:])
        prepared = (await self._capability_writes.prepare_terminal(
            commit.execution.execution_id, capability_run_id, stores[0].storage_group,
        ) if self._capability_writes is not None else None)
        if prepared is not None:
            stores.extend(prepared.stores)
            if turn_fence is not None and not _same_group(stores):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH,
                              "A source-owned terminal commit cannot publish across SQL groups")
        fresh_record_keys: dict[StateStore, tuple[bytes, ...]] = {}
        if (shared_archive is not None
                and isinstance(stores[0].storage_group, GroupRecordReader)
                and type(self._execution) is ExecutionRepositoryImpl
                and type(self._conversation) is SessionRepositoryImpl
                and type(self._conversation_history) is ConversationHistoryRepositoryImpl
                and type(self._conversation_run_store) in {StateStepArchive, ModelInteractionStateStepArchive}
                and conversation_agent_run is not None and prepared_conversation
                and session_id is not None and next_cursor is not None):
            content = await terminal_archives[0].transcript_repository.content_archive(create=True)
            entries = [
                (self._execution.state_store, self._execution.terminal_record_keys(
                    commit.execution, include_history_seal=seal is not None,
                )),
                (content.store, content.publication_record_keys(shared_archive)),
                (self._conversation.state_store, (
                    self._conversation.session_record_key(session_id),
                    self._conversation_history.history_record_key(next_cursor.history_id),
                )),
                *(await self._conversation_run_store.checkpoint_publication_record_keys(
                    conversation_agent_run, prepared_conversation[0],
                )).items(),
            ]
            if all(store.storage_group is stores[0].storage_group for store, _keys in entries):
                for store, keys in entries:
                    fresh_record_keys[store] = tuple(dict.fromkeys((*fresh_record_keys.get(store, ()), *keys)))
                stores = list(_dedupe_stores((*stores, *fresh_record_keys)))
        if fresh_record_keys:
            if start_identity is not None:
                store = self._execution.state_store
                fresh_record_keys[store] = (*fresh_record_keys.get(store, ()), self._execution.start_idempotency_record_key(start_identity))
            if session_turn is not None and session_id is not None:
                store = self._conversation.state_store
                fresh_record_keys[store] = (*fresh_record_keys.get(store, ()), *self._conversation.timeline_commit_record_keys(
                    session_id, start_turn_seq=session_turn.turn_seq, end_turn_seq=session_turn.turn_seq + 1,
                ))
        try:
            async def callback(group: StateGroupTransaction) -> ExecutionTerminalCommitResult:
                nonlocal effective_commit, next_cursor
                if turn_fence is not None:
                    await turn_fence.guard(commit.execution.execution_id)
                if isinstance(self._execution, ExecutionRepositoryImpl):
                    await self._execution.prefetch_terminal_records(
                        commit.execution.execution_id, additional_records=fresh_record_keys,
                        **({"terminal_write_sources": True} if type(self._execution) is ExecutionRepositoryImpl else {}),
                    )
                if fresh_record_keys and isinstance(group, GroupRecordReader):
                    await group.get_records(fresh_record_keys)
                execution_transaction = group.transaction(self._execution.state_store)
                closed_result = None
                final_session = turn_commit = None
                if (type(self._execution) is ExecutionRepositoryImpl
                        and not commit.execution.durable_trace and execution_run is None):
                    effective_commit = await self._effective_terminal_commit(
                        execution_transaction, commit, expected_execution=expected_execution, start_identity=start_identity,
                    )
                    # Establish the execution-first fence and final control CAS
                    # before dependent writes in this same atomic transaction.
                    closed_result = await self._execution.commit_closed_terminal_in_transaction(
                        execution_transaction, effective_commit, pending_events=audit_events,
                    )
                else:
                    if commit.producer_generation is not None:
                        execution_guard = await self._execution.require_execution_producer_in_transaction(
                            execution_transaction, commit.execution.execution_id,
                            expected_producer_generation=commit.producer_generation,
                        )
                    else:
                        execution_guard = await self._execution.require_execution_history_write_in_transaction(
                            execution_transaction, commit.execution.execution_id,
                        )
                    effective_commit = await self._effective_terminal_commit(
                        execution_transaction,
                        commit,
                        expected_execution=expected_execution, start_identity=start_identity,
                    )
                if shared_archive is not None:
                    await terminal_archives[0].transcript_repository.publish_archive(shared_archive)
                if session_id is not None:
                    conversation_transaction = group.transaction(self._conversation.state_store)
                    if conversation_agent_run is None or conversation_checkpoint is None:
                        if publish_turn:
                            final_session, turn_commit = await self._conversation.publish_and_release_turn_in_transaction(
                                conversation_transaction, session_id, tenant_id=self._tenant_id,
                                execution_id=commit.execution.execution_id,
                                start_message_index=0 if timeline_range is None else timeline_range[0],
                                end_message_index=0 if timeline_range is None else timeline_range[1],
                                history_unavailable=commit.execution.invalidates_session_history,
                                allow_unadmitted=commit.execution.started_at is None,
                            )
                        else:
                            final_session = await self._conversation.release_execution_in_transaction(
                                conversation_transaction,
                                session_id,
                                tenant_id=self._tenant_id,
                                execution_id=commit.execution.execution_id,
                                history_unavailable=commit.execution.invalidates_session_history,
                            )
                    else:
                        if next_cursor is None or self._conversation_run_store is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_cursor_or_store_missing"},
                            )
                        sequence = await self._conversation_run_store.materialize_checkpoint_in_transaction(
                            group.transaction(self._conversation_run_store.state_store),
                            conversation_agent_run,
                            prepared_conversation[0],
                        )
                        next_cursor = self._pin_conversation_cursor(
                            next_cursor, prepared_conversation[0], sequence,
                        )
                        session = await self._conversation.get_in_transaction(
                            conversation_transaction,
                            session_id,
                            tenant_id=self._tenant_id,
                        )
                        await self._promote_history_in_transaction(
                            conversation_transaction,
                            session,
                            prepared_conversation[0],
                        )
                        final_session = await self._conversation.complete_execution_in_transaction(
                            conversation_transaction,
                            session_id,
                            tenant_id=self._tenant_id,
                            execution_id=commit.execution.execution_id,
                            expected=expected_cursor,
                            next_cursor=next_cursor,
                            history_quality="complete",
                        )
                        if timeline_range is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_message_range_missing"},
                            )
                        turn_commit = await self._conversation.commit_timeline_turn_in_transaction(
                            conversation_transaction,
                            session_id,
                            tenant_id=self._tenant_id,
                            execution_id=commit.execution.execution_id,
                            start_message_index=timeline_range[0],
                            end_message_index=timeline_range[1],
                            admitted_turn=session_turn,
                        )
                elif conversation_agent_run is not None:
                    await self._conversation_run_store.materialize_checkpoint_in_transaction(
                        group.transaction(self._conversation_run_store.state_store),
                        conversation_agent_run, prepared_conversation[0],
                    )
                if execution_run is not None:
                    execution_transaction_for_steps = group.transaction(
                        self._execution_run_store.state_store
                    )
                    if execution_projections:
                        for projection in terminal_projections:
                            await self._execution_run_store.sync_projection_in_transaction(
                                execution_transaction_for_steps,
                                projection.run,
                                events=projection.events,
                                checkpoints=projection.checkpoints,
                                interactions=projection.interactions,
                                observation=projection.observation,
                                producer_generation=projection.producer_generation,
                                archive=projection.archive,
                                execution_id=commit.execution.execution_id,
                                execution_guard=execution_guard,
                            )
                    else:
                        await self._execution_run_store.sync_projection_in_transaction(
                            execution_transaction_for_steps,
                            execution_run,
                            events=execution_events,
                            checkpoints=(
                                prepared_execution.checkpoints
                                if isinstance(
                                    prepared_execution,
                                    PreparedAgentRunCheckpointBatch,
                                )
                                else ()
                            ),
                            execution_id=commit.execution.execution_id,
                            execution_guard=execution_guard,
                        )
                if prepared is not None:
                    await prepared.apply(group)
                if shared_archive is not None:
                    await terminal_archives[0].transcript_repository.publish_native_archive(
                        group.transaction(terminal_archives[0].state_store), shared_archive, owner_written=True,
                    )
                    if self._execution_run_store is not None:
                        for projection in terminal_projections:
                            await self._execution_run_store.share_published_content(
                                projection.run, execution_id=commit.execution.execution_id,
                                checkpoints=projection.checkpoints, observation=projection.observation,
                                archive=shared_archive,
                            )
                        if not terminal_projections and execution_run is not None:
                            await self._execution_run_store.share_published_content(
                                execution_run, execution_id=commit.execution.execution_id,
                                checkpoints=tuple(prepared_execution), observation=None, archive=shared_archive,
                            )
                if closed_result is None:
                    if seal is not None:
                        await self._execution.put_history_seal_in_transaction(execution_transaction, seal)
                    if result_source is None:
                        closed_result = await self._execution.commit_terminal_in_transaction(
                            execution_transaction, effective_commit, pending_events=audit_events,
                        )
                    else:
                        closed_result = await self._execution.commit_terminal_in_transaction(
                            execution_transaction, effective_commit, pending_events=audit_events, result_source=result_source,
                        )
                if closed_result.execution.recovery_state is ExecutionRecoveryState.HANDOFF:
                    return closed_result
                observed = (await self._execution.confirm_terminal_write_in_transaction(
                        execution_transaction, closed_result)
                    if isinstance(self._execution, ExecutionRepositoryImpl)
                    and isinstance(closed_result, ExecutionTerminalWriteReceipt)
                    else await self._execution.get_observed_in_transaction(
                        execution_transaction, closed_result.execution.execution_id, tenant_id=self._tenant_id,
                    ))
                if observed is None or observed.value != closed_result.execution:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "terminal_execution_readback_differs_from_closed_result"},
                    )
                after_image = None
                if (isinstance(closed_result, ExecutionTerminalWriteReceipt)
                        and type(self._conversation) is SessionRepositoryImpl and final_session is not None
                        and turn_commit is not None and final_session.active_execution_id is None):
                    messages = (() if turn_commit.start_message_index == turn_commit.end_message_index else
                        prepared_conversation.session_turn_messages(
                            turn_commit, inherited_message_count=timeline_history.inherited_message_count,
                        ) if isinstance(prepared_conversation, PreparedAgentRunCheckpointBatch)
                        and timeline_history is not None else None)
                    if messages is not None:
                        after_image = SessionTurnAfterImage(
                            turn_commit, final_session.owner_principal_id, final_session.revision,
                            messages, commit.result.output,
                        )
                return ExecutionTerminalPublication(
                    closed_result.execution, closed_result.result, observed=observed,
                    session_released=session_id is not None, history_seal=seal, turn_after_image=after_image,
                )

            async def readback() -> CommitObservation[ExecutionTerminalCommitResult]:
                try:
                    visible = await self._terminal_targets_visible(
                        effective_commit,
                        expected_execution=expected_execution,
                        pending_event_count=len(audit_events),
                        session_id=session_id,
                        next_cursor=next_cursor,
                        conversation_agent_run=conversation_agent_run,
                        conversation_checkpoint=conversation_checkpoint,
                        prepared_conversation_checkpoint=prepared_conversation[0] if prepared_conversation else None,
                        execution_run=execution_run,
                        execution_events=execution_events,
                        execution_checkpoints=execution_checkpoints,
                        execution_projections=execution_projections,
                        audit_events=audit_events,
                    )
                    if not visible:
                        return CommitObservation(DurableCommitState.NOT_COMMITTED)
                    if prepared is not None and not await prepared.readback():
                        return CommitObservation(
                            DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                            error=AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_checkpoint_prefix_not_confirmed"},
                            ),
                        )
                    execution = await read_execution(self._execution,
                        commit.execution.execution_id,
                        tenant_id=self._tenant_id,
                    )
                    if execution is None:
                        return CommitObservation(
                            DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                            error=AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "runtime_commit", "reason": "terminal_checkpoint_readback_execution_missing"},
                            ),
                        )
                    return CommitObservation(
                        DurableCommitState.COMMITTED,
                        value=ExecutionTerminalCommitResult(
                            execution,
                            commit.result,
                        ),
                    )
                except AIError as error:
                    if error.code is ErrorCode.EXECUTION_RESULT_CONFLICT:
                        return CommitObservation(DurableCommitState.NOT_COMMITTED, error=error)
                    if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                        return CommitObservation(
                            DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                            error=error,
                        )
                    return CommitObservation(
                        DurableCommitState.UNRESOLVED,
                        error=error,
                    )

            publication_confirmed = False

            async def publish_terminal() -> ExecutionTerminalCommitResult:
                nonlocal publication_confirmed
                value = await stores[0].storage_group.mutate(stores, callback)
                publication_confirmed = True
                return value

            result = await run_durable_commit(
                publish_terminal,
                readback,
                background_tasks=owner_tasks,
            )
            if result.state is DurableCommitState.COMMITTED:
                if result.value is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "confirmed_terminal_checkpoint_receipt_missing"},
                    )
                if prepared is not None:
                    await prepared.settle()
                if publication_confirmed and publish_turn and next_cursor is not None and prepared_conversation:
                    await self._confirm_conversation_context(self._conversation_run_store, next_cursor, prepared_conversation[0], archive_records=shared_archive)
                if result.cancelled:
                    raise asyncio.CancelledError
                return result.value
            if result.state is DurableCommitState.NOT_COMMITTED:
                if result.error is not None:
                    raise result.error
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    "terminal checkpoint left partial durable state",
                ) from result.error
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "terminal_checkpoint_commit"}) from result.error
        finally:
            if prepared is not None:
                await prepared.abort()

    async def _commit_split_terminal_checkpoint(
        self, commit: ExecutionTerminalCommit, *,
        expected_execution: ExecutionRecord | None,
        start_identity: IdempotencyRecord | None,
        capability_run_id: str | None,
        conversation: TerminalConversationWrite,
        trace: TerminalTraceWrite,
        archive_preparation: _TerminalArchivePreparation,
        audit_events: Sequence[ExecutionEventAppend],
        owner_tasks: "set[asyncio.Task[object]]",
        seal: ExecutionHistorySealRecord | None,
        publish_turn: bool,
    ) -> ExecutionTerminalCommitResult:
        """Publish a terminal result across independently owned storage groups."""
        session_id = conversation.session_id
        expected_cursor = conversation.expected_cursor
        conversation_agent_run = conversation.run
        conversation_checkpoint = archive_preparation.conversation_checkpoint
        next_cursor = archive_preparation.next_cursor
        prepared_conversation = archive_preparation.prepared_conversation
        prepared_execution = archive_preparation.prepared_execution
        timeline_range = archive_preparation.timeline_range
        execution_run = trace.run
        execution_events = trace.events
        execution_checkpoints = trace.checkpoints
        execution_projections = trace.projections
        effective_commit = commit
        if (session_id is not None and commit.execution.started_at is None
                and (commit.execution.recovery is None
                     or commit.execution.recovery.handoff_phase is RecoveryHandoffPhase.NONE)):
            # A rejected split-store admission can still own the session. Keep
            # its release obligation on the terminal row until it is confirmed.
            handoff = RecoveryTerminalHandoff(
                outcome=RecoveryTerminalOutcome(
                    terminal_status=commit.execution.status,
                    error_code=commit.execution.error_code,
                    safe_error_details=commit.execution.safe_error_details,
                    stop_reason=commit.result.stop_reason,
                    output=commit.result.output,
                    object_source_domain=None,
                    usage=commit.result.usage,
                    terminal_event_type=commit.terminal_event_type,
                    terminal_event_payload=commit.terminal_event_payload,
                    result_created_at=commit.result.created_at,
                    error_diagnostics=commit.execution.error_diagnostics,
                ),
                source_agent_run_id=None,
                conversation=None,
            )
            commit = replace(commit, execution=replace(
                commit.execution,
                recovery=replace(
                    commit.execution.recovery or ExecutionRecoveryDetail(),
                    handoff_phase=RecoveryHandoffPhase.PREPARED,
                    terminal_handoff=handoff,
                    pending_tools=None,
                ),
            ))
            effective_commit = commit
        if session_id is None and conversation_agent_run is not None:
            await self._materialize_prepared_checkpoint_with_reconciliation(
                self._conversation_run_store, conversation_agent_run, prepared_conversation,
            )
        if session_id is not None and conversation_agent_run is not None and conversation_checkpoint is not None:
            if next_cursor is None or self._conversation_run_store is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_cursor_or_store_missing"},
                )

            conversation_stores = [
                self._conversation.state_store,
                self._conversation_run_store.state_store,
            ]

            async def commit_conversation(group: StateGroupTransaction) -> None:
                nonlocal next_cursor
                conversation_transaction = group.transaction(self._conversation.state_store)
                sequence = await self._conversation_run_store.materialize_checkpoint_in_transaction(
                    group.transaction(self._conversation_run_store.state_store),
                    conversation_agent_run,
                    prepared_conversation[0],
                )
                next_cursor = self._pin_conversation_cursor(
                    next_cursor, prepared_conversation[0], sequence,
                )
                session = await self._conversation.get_in_transaction(
                    conversation_transaction,
                    session_id,
                    tenant_id=self._tenant_id,
                )
                await self._promote_history_in_transaction(
                    conversation_transaction,
                    session,
                    prepared_conversation[0],
                )
                await self._conversation.advance_continuation_in_transaction(
                    group.transaction(self._conversation.state_store),
                    session_id,
                    tenant_id=self._tenant_id,
                    execution_id=commit.execution.execution_id,
                    expected=expected_cursor,
                    next_cursor=next_cursor,
                    release_execution=False,
                    history_quality="complete",
                )
                if timeline_range is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_message_range_missing"},
                    )

            if _same_group(conversation_stores):
                for attempt in range(2):
                    try:
                        await self._conversation.state_store.storage_group.mutate(
                            conversation_stores,
                            commit_conversation,
                        )
                        break
                    except AIError as error:
                        if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN or attempt == 1:
                            raise
                        if await self._conversation_target_visible(
                            session_id,
                            tenant_id=self._tenant_id,
                            execution_id=commit.execution.execution_id,
                            next_cursor=next_cursor,
                            run=conversation_agent_run,
                            checkpoint=conversation_checkpoint,
                        ):
                            break
            else:
                await self._materialize_prepared_checkpoint_with_reconciliation(
                    self._conversation_run_store,
                    conversation_agent_run,
                    prepared_conversation,
                )
                next_cursor = await self._readback_conversation_cursor(
                    self._conversation_run_store, next_cursor, prepared_conversation[0],
                )

                async def commit_conversation_state(
                    transaction: StateTransaction,
                ) -> None:
                    session = await self._conversation.get_in_transaction(
                        transaction,
                        session_id,
                        tenant_id=self._tenant_id,
                    )
                    await self._promote_history_in_transaction(
                        transaction,
                        session,
                        prepared_conversation[0],
                    )
                    await self._conversation.advance_continuation_in_transaction(
                        transaction,
                        session_id,
                        tenant_id=self._tenant_id,
                        execution_id=commit.execution.execution_id,
                        expected=expected_cursor,
                        next_cursor=next_cursor,
                        release_execution=False,
                        history_quality="complete",
                    )
                    if timeline_range is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_message_range_missing"},
                        )

                for attempt in range(2):
                    try:
                        await self._conversation.state_store.mutate(
                            commit_conversation_state
                        )
                        break
                    except AIError as error:
                        if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN or attempt == 1:
                            raise
                        session = await load_command_session(self._conversation,
                            session_id,
                            tenant_id=self._tenant_id,
                        )
                        if session is not None and session.continuation == next_cursor:
                            break

        execution_stores = [self._execution.state_store]
        if execution_run is not None:
            if self._execution_run_store is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_run_store_missing"},
                )
            execution_stores.extend(self._execution_run_store.transaction_stores)
        execution_run_store_in_transaction = False
        execution_prefix: "PreparedCapabilityWrites | None" = None

        async def commit_execution(group: StateGroupTransaction) -> ExecutionTerminalCommitResult:
            nonlocal effective_commit
            execution_transaction = group.transaction(self._execution.state_store)
            if commit.producer_generation is not None:
                execution_guard = await self._execution.require_execution_producer_in_transaction(
                    execution_transaction, commit.execution.execution_id,
                    expected_producer_generation=commit.producer_generation,
                )
            else:
                execution_guard = await self._execution.require_execution_history_write_in_transaction(
                    execution_transaction, commit.execution.execution_id,
                )
            effective_commit = await self._effective_terminal_commit(
                execution_transaction, commit, expected_execution=expected_execution, start_identity=start_identity,
            )
            if execution_run is not None and execution_run_store_in_transaction:
                execution_transaction_for_steps = group.transaction(
                    self._execution_run_store.state_store
                )
                if execution_projections:
                    for projection in execution_projections:
                        await self._execution_run_store.sync_projection_in_transaction(
                            execution_transaction_for_steps,
                            projection.run,
                            events=projection.events,
                            checkpoints=projection.checkpoints,
                            interactions=projection.interactions,
                            observation=projection.observation,
                            producer_generation=projection.producer_generation,
                            archive=projection.archive,
                            execution_id=commit.execution.execution_id,
                            execution_guard=execution_guard,
                        )
                else:
                    await self._execution_run_store.sync_projection_in_transaction(
                        execution_transaction_for_steps,
                        execution_run,
                        events=execution_events,
                        checkpoints=(
                            prepared_execution.checkpoints
                            if isinstance(
                                prepared_execution,
                                PreparedAgentRunCheckpointBatch,
                            )
                            else ()
                        ),
                        execution_id=commit.execution.execution_id,
                        execution_guard=execution_guard,
                    )
            if seal is not None:
                await self._execution.put_history_seal_in_transaction(execution_transaction, seal)
            if execution_prefix is not None:
                await execution_prefix.apply(group)
            return await self._execution.commit_terminal_in_transaction(
                execution_transaction,
                effective_commit,
                pending_events=audit_events,
            )

        async def execution_target_visible() -> bool:
            return await self._terminal_targets_visible(
                effective_commit,
                expected_execution=expected_execution,
                pending_event_count=len(audit_events),
                session_id=session_id,
                next_cursor=next_cursor,
                conversation_agent_run=conversation_agent_run,
                conversation_checkpoint=conversation_checkpoint,
                prepared_conversation_checkpoint=prepared_conversation[0] if prepared_conversation else None,
                execution_run=execution_run,
                execution_events=execution_events,
                execution_checkpoints=execution_checkpoints,
                execution_projections=execution_projections,
                audit_events=audit_events,
                require_session_release=False,
            )

        async def commit_execution_with_reconciliation(
            stores: Sequence[StateStore],
        ) -> ExecutionTerminalCommitResult:
            nonlocal execution_prefix
            execution_prefix = (await self._capability_writes.prepare_terminal(
                commit.execution.execution_id, capability_run_id, self._execution.state_store.storage_group,
            ) if self._capability_writes is not None else None)
            if execution_prefix is not None:
                stores = tuple(_dedupe_stores((*stores, *execution_prefix.stores)))
            try:
                async def readback() -> CommitObservation[ExecutionTerminalCommitResult]:
                    try:
                        if not await execution_target_visible():
                            return CommitObservation(
                                DurableCommitState.NOT_COMMITTED
                            )
                        if execution_prefix is not None and not await execution_prefix.readback():
                            return CommitObservation(
                                DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                                error=AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_archive_prefix_not_confirmed"},
                                ),
                            )
                        execution = await read_execution(self._execution,
                            commit.execution.execution_id,
                            tenant_id=self._tenant_id,
                        )
                        if execution is None:
                            return CommitObservation(
                                DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                                error=AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "runtime_commit", "reason": "terminal_reconciliation_execution_missing"},
                                ),
                            )
                        return CommitObservation(
                            DurableCommitState.COMMITTED,
                            value=ExecutionTerminalCommitResult(
                                execution,
                                commit.result,
                            ),
                        )
                    except AIError as error:
                        if error.code is ErrorCode.EXECUTION_RESULT_CONFLICT:
                            return CommitObservation(DurableCommitState.NOT_COMMITTED, error=error)
                        if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                            return CommitObservation(
                                DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                                error=error,
                            )
                        return CommitObservation(
                            DurableCommitState.UNRESOLVED,
                            error=error,
                        )

                outcome = await run_durable_commit(
                    lambda: self._execution.state_store.storage_group.mutate(
                        stores,
                        commit_execution,
                    ),
                    readback,
                    background_tasks=owner_tasks,
                )
                if outcome.state is DurableCommitState.COMMITTED:
                    if outcome.value is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "confirmed_execution_commit_receipt_missing"},
                        )
                    if execution_prefix is not None:
                        await execution_prefix.settle()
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
                        "terminal checkpoint left partial durable state",
                    ) from outcome.error
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "execution_commit_reconciliation"}) from outcome.error

            finally:
                if execution_prefix is not None:
                    await execution_prefix.abort()

        if await execution_target_visible():
            if self._capability_writes is not None:
                prefix = await self._capability_writes.prepare_terminal(
                    commit.execution.execution_id, capability_run_id, self._execution.state_store.storage_group,
                )
                try:
                    if not await prefix.readback():
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "runtime_commit", "reason": "terminal_archive_prefix_not_confirmed"},
                        )
                    await prefix.settle()
                finally:
                    await prefix.abort()
            execution = await read_execution(self._execution,
                commit.execution.execution_id,
                tenant_id=self._tenant_id,
            )
            if execution is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_readback_record_missing"},
                )
            result = ExecutionTerminalCommitResult(execution, commit.result)
        elif _same_group(execution_stores):
            execution_run_store_in_transaction = execution_run is not None
            result = await commit_execution_with_reconciliation(execution_stores)
        else:
            if execution_projections:
                for projection in execution_projections:
                    await self._sync_prepared_projection_with_reconciliation(
                        self._execution_run_store,
                        projection,
                        execution_id=commit.execution.execution_id,
                    )
            elif execution_run is not None:
                await self._sync_projection_with_reconciliation(
                    execution_run,
                    execution_id=commit.execution.execution_id,
                    events=execution_events,
                    checkpoints=execution_checkpoints,
                )
            terminal_stores = [self._execution.state_store]
            result = await commit_execution_with_reconciliation(terminal_stores)
        if session_id is not None:
            async def release_conversation(transaction: StateTransaction) -> None:
                if publish_turn:
                    await self._conversation.publish_and_release_turn_in_transaction(
                        transaction, session_id, tenant_id=self._tenant_id,
                        execution_id=commit.execution.execution_id,
                        start_message_index=0 if timeline_range is None else timeline_range[0],
                        end_message_index=0 if timeline_range is None else timeline_range[1],
                        history_unavailable=commit.execution.invalidates_session_history,
                        allow_unadmitted=commit.execution.started_at is None,
                    )
                else:
                    await self._conversation.release_execution_in_transaction(
                        transaction, session_id, tenant_id=self._tenant_id,
                        execution_id=commit.execution.execution_id,
                        history_unavailable=commit.execution.invalidates_session_history,
                    )

            for attempt in range(2):
                try:
                    await self._conversation.state_store.mutate(release_conversation)
                    break
                except AIError as error:
                    if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN or attempt == 1:
                        raise
                    session = await load_command_session(self._conversation, session_id, tenant_id=self._tenant_id)
                    if session is not None and session.active_execution_id is None:
                        if publish_turn:
                            await self.verify_conversation_turn(result.execution, result.result)
                        break
        return result

    async def finish_conversation_turn(
        self, execution: ExecutionRecord, result: ResultRecord | None,
        *, message_range: tuple[int, int] | None = None,
    ) -> None:
        """Finish a retained turn from its durable terminal outcome before releasing admission."""
        if execution.session_id is None or not execution.conversation:
            return
        if execution.status is ExecutionStatus.SUCCEEDED and message_range is None:
            await self.verify_conversation_turn(execution, result)
            return
        if result is None or execution.completed_at is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_turn_completion_result_or_timestamp_missing"},
            )
        start, end = (0, 0) if message_range is None else message_range

        async def finish(transaction: StateTransaction) -> None:
            await self._conversation.publish_and_release_turn_in_transaction(
                transaction, execution.session_id, tenant_id=self._tenant_id,
                execution_id=execution.execution_id, start_message_index=start, end_message_index=end,
                history_unavailable=execution.invalidates_session_history,
                allow_unadmitted=execution.started_at is None,
            )

        try:
            await self._conversation.state_store.mutate(finish)
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise
            await self.verify_conversation_turn(execution, result)

    async def verify_conversation_turn(
        self, execution: ExecutionRecord, result: ResultRecord | None,
    ) -> None:
        if execution.session_id is None or not execution.conversation:
            return
        if result is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_turn_readback_result_missing"},
            )
        value = await self._conversation.state_store.read(
            lambda transaction: self._conversation.pending_turn_commit_in_transaction(
                transaction, session_id=execution.session_id, execution_id=execution.execution_id,
                allow_unadmitted=execution.started_at is None,
            )
        )
        if value is None:
            return
        if (execution.completed_at is None or execution.result != result
                or value.execution_id != execution.execution_id or value.session_id != execution.session_id):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_turn_completion_or_owner_differs"},
            )

    async def _materialize_prepared_checkpoint_with_reconciliation(
        self,
        archive: StateStepArchive,
        run: AgentRunRecord,
        batch: PreparedAgentRunCheckpointBatch,
        *,
        execution_id: str | None = None,
    ) -> None:
        if len(batch) != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "materialized_checkpoint_batch_not_singleton"},
            )
        prepared = batch[0]
        if await self._prepared_checkpoint_visible(archive, run, prepared):
            return

        await archive.prepare_run_registration(run)

        async def materialize(transaction: StateTransaction) -> None:
            await archive.materialize_checkpoint_in_transaction(
                transaction,
                run,
                prepared,
                execution_id=execution_id,
            )

        async def readback() -> CommitObservation[None]:
            try:
                visible = await self._prepared_checkpoint_visible(archive, run, prepared)
            except AIError as error:
                if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=error,
                    )
                return CommitObservation(DurableCommitState.UNRESOLVED, error=error)
            return CommitObservation(
                DurableCommitState.COMMITTED
                if visible
                else DurableCommitState.NOT_COMMITTED
            )

        async def operation() -> None:
            await archive.state_store.storage_group.mutate(
                archive.transaction_stores,
                lambda group: materialize(group.transaction(archive.state_store)),
            )

        await commit_or_raise(operation, readback, background_tasks=self._background_tasks)

    async def _sync_prepared_projection_with_reconciliation(
        self,
        archive: StateStepArchive | None,
        projection: PreparedExecutionProjection,
        *,
        execution_id: str,
    ) -> None:
        if archive is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "prepared_projection_archive_missing"},
            )

        async def sync() -> None:
            await archive.sync_prepared_projection(
                projection.run,
                events=projection.events,
                checkpoints=projection.checkpoints,
                interactions=projection.interactions,
                observation=projection.observation,
                producer_generation=projection.producer_generation,
                archive=projection.archive,
                execution_id=execution_id,
            )

        async def readback() -> CommitObservation[None]:
            try:
                visible = await archive.verify_execution_projection_head(projection)
            except AIError as error:
                if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=error,
                    )
                return CommitObservation(DurableCommitState.UNRESOLVED, error=error)
            return CommitObservation(
                DurableCommitState.COMMITTED
                if visible
                else DurableCommitState.NOT_COMMITTED
            )

        await commit_or_raise(sync, readback, background_tasks=self._background_tasks)

    async def _prepared_checkpoint_visible(
        self,
        archive: StateStepArchive,
        run: AgentRunRecord,
        prepared: PreparedAgentRunCheckpoint,
    ) -> bool:
        if await archive.get_agent_run(agent_run_id=run.agent_run_id) != run:
            return False
        checkpoint = await archive.latest_checkpoint(
            agent_run_id=run.agent_run_id,
            include_interrupted=True,
        )
        if checkpoint is None:
            return False
        sequence = await archive.latest_checkpoint_sequence(agent_run_id=run.agent_run_id)
        stored = await archive.checkpoint_at_sequence(agent_run_id=run.agent_run_id, checkpoint_sequence=sequence)
        return (
            checkpoint.step_index == prepared.stored.step_index
            and checkpoint.timestamp == prepared.stored.timestamp
            and checkpoint.state == prepared.stored.state
            and stored == prepared.stored
        )

    async def _step_checkpoint_visible(
        self,
        archive: StateStepArchive,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
    ) -> bool:
        return (
            await archive.get_agent_run(agent_run_id=run.agent_run_id) == run
            and await archive.verify_checkpoint_projection(
                agent_run_id=run.agent_run_id,
                checkpoint=checkpoint,
            )
        )

    async def _conversation_target_visible(
        self,
        session_id: str,
        *,
        tenant_id: str,
        execution_id: str,
        next_cursor: ConversationCursor,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
    ) -> bool:
        session = await load_command_session(self._conversation, session_id, tenant_id=tenant_id)
        return (
            session is not None
            and session.active_execution_id == execution_id
            and session.continuation == next_cursor
            and self._conversation_run_store is not None
            and await self._step_checkpoint_visible(
                self._conversation_run_store,
                run,
                checkpoint,
            )
        )

    async def _sync_projection_with_reconciliation(
        self,
        run: AgentRunRecord,
        *,
        execution_id: str,
        events: Sequence[StepEvent],
        checkpoints: Sequence[AgentRunCheckpoint],
    ) -> None:
        if self._execution_run_store is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "execution_projection_archive_missing"},
            )
        async def operation() -> None:
            await self._execution_run_store.sync_projection(
                run,
                events=events,
                checkpoints=checkpoints,
                execution_id=execution_id,
            )

        async def readback() -> CommitObservation[None]:
            try:
                stored_run = await self._execution_run_store.get_agent_run(agent_run_id=run.agent_run_id)
                stored_events = await self._execution_run_store.list_events(
                    agent_run_id=run.agent_run_id
                )
                stored_checkpoint = await self._execution_run_store.latest_checkpoint(
                    agent_run_id=run.agent_run_id,
                    include_interrupted=True,
                )
            except AIError as error:
                if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=error,
                    )
                return CommitObservation(
                    DurableCommitState.UNRESOLVED,
                    error=error,
                )
            if stored_run is not None and stored_run != run:
                return CommitObservation(
                    DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                    error=AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "projection_readback_run_differs"},
                    ),
                )
            visible = (
                stored_run == run
                and (
                    not events
                    or tuple(stored_events[-len(events) :]) == tuple(events)
                )
                and (not checkpoints or stored_checkpoint == checkpoints[-1])
            )
            return CommitObservation(
                DurableCommitState.COMMITTED
                if visible
                else DurableCommitState.NOT_COMMITTED
            )

        result = await run_durable_commit(
            operation,
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED:
            if result.cancelled:
                raise asyncio.CancelledError
            return
        if result.state is DurableCommitState.NOT_COMMITTED:
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                "execution projection left partial durable state",
            ) from result.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "execution_projection_reconciliation"}) from result.error

    def _require_conversation(self) -> None:
        if self._conversation is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

    def _require_checkpoint(self) -> None:
        if self._checkpoint is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

    async def _effective_terminal_commit(
        self,
        transaction: StateTransaction,
        commit: ExecutionTerminalCommit,
        *,
        expected_execution: ExecutionRecord | None = None,
        start_identity: IdempotencyRecord | None = None,
    ) -> ExecutionTerminalCommit:
        commit = replace(commit, execution=commit.execution.finalize_terminal(commit.result))
        if expected_execution is not None:
            current = await self._execution.get_in_transaction(
                transaction, commit.execution.execution_id, tenant_id=self._tenant_id,
            )
            if current is None or not _same_execution_except_hold_metadata(current, expected_execution):
                raise AIError(ErrorCode.EXECUTION_RESULT_CONFLICT)
            commit = replace(
                commit,
                expected_revision=current.revision,
                execution=replace(
                    commit.execution,
                    dependency_hold_ids=current.dependency_hold_ids,
                    updated_at=max(commit.execution.updated_at, current.updated_at),
                ),
            )
        if commit.idempotency is not None:
            return commit
        return replace(
            commit,
            idempotency=await self._execution.terminal_idempotency_in_transaction(
                transaction,
                commit, **({"identity": start_identity} if type(self._execution) is ExecutionRepositoryImpl else {}),
            ),
        )


    async def _terminal_targets_visible(
        self,
        commit: ExecutionTerminalCommit,
        *,
        expected_execution: ExecutionRecord | None = None,
        pending_event_count: int,
        session_id: str | None,
        next_cursor: ConversationCursor | None,
        conversation_agent_run: AgentRunRecord | None,
        conversation_checkpoint: AgentRunCheckpoint | None,
        prepared_conversation_checkpoint: PreparedAgentRunCheckpoint | None,
        execution_run: AgentRunRecord | None,
        execution_events: Sequence[StepEvent],
        execution_checkpoints: Sequence[AgentRunCheckpoint],
        execution_projections: Sequence[PreparedExecutionProjection],
        audit_events: Sequence[ExecutionEventAppend],
        require_session_release: bool = True,
    ) -> bool:
        execution = await read_execution(self._execution,
            commit.execution.execution_id,
            tenant_id=self._tenant_id,
        )
        if execution is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_readback_execution_missing"},
            )
        if (
            execution.status not in {
                ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
            }
            if expected_execution is not None
            else execution.revision == commit.expected_revision
            and execution.event_seq == commit.expected_event_seq
        ):
            seal = await self._execution.get_history_seal(execution.execution_id, tenant_id=self._tenant_id)
            if execution.history_seal_digest is not None or seal is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "execution_history_seal_without_terminal_receipt"},
                )
            if expected_execution is not None and not _same_execution_except_hold_metadata(execution, expected_execution):
                raise AIError(ErrorCode.EXECUTION_RESULT_CONFLICT)
            return False
        expected_revision = commit.expected_revision + pending_event_count + 1
        expected_event_seq = commit.expected_event_seq + pending_event_count + 1
        expected_terminal = replace(
            commit.execution,
            revision=expected_revision,
            event_seq=expected_event_seq,
            result=commit.result,
        ).finalize_terminal(commit.result)
        if not _same_execution_except_hold_metadata(execution, expected_terminal):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_execution_does_not_match_candidate"},
            )
        history_seal = await self._execution.get_history_seal(
            commit.execution.execution_id,
            tenant_id=self._tenant_id,
        ) if execution.durable_trace else None
        if execution.durable_trace and history_seal is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "durable_terminal_history_seal_missing"},
            )
        if execution.history_seal_digest != (None if history_seal is None else history_seal.seal_digest):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_execution_history_seal_digest_mismatch"},
            )
        if execution.durable_trace and (execution_projections or execution_run is None):
            expected_seal = _execution_history_seal(
                commit,
                audit_events=audit_events,
                projections=execution_projections,
                current_run=execution_run,
                current_events=execution_events,
                current_batch=None,
            )
            if history_seal != expected_seal:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_history_seal_differs_from_expected"},
                )
        if execution_projections:
            if self._execution_run_store is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_run_store_missing"},
                )
            for projection in execution_projections:
                if not await self._execution_run_store.verify_execution_projection_head(
                    projection
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "terminal_execution_projection_head_not_confirmed"},
                    )
        idempotency = await self._execution.get_terminal_idempotency(
            commit.execution.execution_id,
            tenant_id=self._tenant_id,
        )
        if idempotency is not None:
            expected_status = (
                IdempotencyStatus.COMPLETED
                if commit.execution.status is ExecutionStatus.SUCCEEDED
                else IdempotencyStatus.CANCELLED
                if commit.execution.status is ExecutionStatus.CANCELLED
                else IdempotencyStatus.FAILED
            )
            expected_digest = None if commit.result.output is None else commit.result.output.digest
            if (
                idempotency.status is not expected_status
                or idempotency.result_digest != expected_digest
                or idempotency.error_code != commit.execution.error_code
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_idempotency_status_result_or_error_mismatch"},
                )
        if commit.operation is not None:
            if self._operations is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_operation_repository_missing"},
                )
            operation = await self._operations.get(
                commit.operation.operation_id,
                tenant_id=self._tenant_id,
            )
            if (
                operation is None
                or operation.status is not commit.operation.next_status
                or operation.result_ref != commit.operation.result_ref
                or operation.result_digest != commit.operation.result_digest
                or operation.error_code != commit.operation.error_code
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_operation_status_result_or_error_mismatch"},
                )
        events = await self._events.list(
            commit.execution.execution_id,
            tenant_id=self._tenant_id,
            after_event_seq=commit.expected_event_seq,
            limit=pending_event_count + 1,
        )
        expected_events = tuple(audit_events) + (
            ExecutionEventAppend(commit.terminal_event_type, commit.terminal_event_payload),
        )
        if len(events.items) != len(expected_events) or any(
            actual.event_seq != commit.expected_event_seq + index + 1
            or actual.event_type != expected.event_type
            or actual.payload != expected.payload
            for index, (actual, expected) in enumerate(
                zip(events.items, expected_events, strict=True)
            )
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "terminal_event_sequence_type_or_payload_mismatch"},
            )
        if session_id is not None:
            session = await load_command_session(self._conversation,
                session_id,
                tenant_id=self._tenant_id,
            )
            if session is None or require_session_release and session.active_execution_id is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_session_missing_or_occupancy_not_released"},
                )
            if (
                require_session_release
                and commit.execution.invalidates_session_history
                and session.history_quality != "unavailable"
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_session_history_not_marked_unavailable"},
                )
            if (conversation_agent_run is not None and next_cursor is not None
                    and next_cursor.checkpoint_sequence is None and next_cursor.projection_digest is None
                    and prepared_conversation_checkpoint is not None):
                archive = self._conversation_run_store
                if archive is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_archive_missing"},
                    )
                next_cursor = await self._readback_conversation_cursor(
                    archive, next_cursor, prepared_conversation_checkpoint,
                )
            if conversation_agent_run is not None and (
                next_cursor is None or session.continuation != next_cursor
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_session_continuation_cursor_mismatch"},
                )
        if session_id is not None and commit.execution.conversation and require_session_release:
            await self.verify_conversation_turn(execution, commit.result)
        if conversation_agent_run is not None or conversation_checkpoint is not None:
            archive = self._conversation_run_store
            run, checkpoint = conversation_agent_run, conversation_checkpoint
            if archive is None or run is None or checkpoint is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_archive_run_or_checkpoint_missing"},
                )
            stored_run = await archive.get_agent_run(agent_run_id=run.agent_run_id)
            if not await archive.verify_checkpoint_projection(
                agent_run_id=run.agent_run_id,
                checkpoint=checkpoint,
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_checkpoint_projection_mismatch"},
                )
            if stored_run != run:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_conversation_agent_run_readback_differs"},
                )
        if execution_run is not None:
            if self._execution_run_store is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_run_store_missing"},
                )
            stored_run = await self._execution_run_store.get_agent_run(agent_run_id=execution_run.agent_run_id)
            stored_events = await self._execution_run_store.list_events(agent_run_id=execution_run.agent_run_id)
            if stored_run != execution_run:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_agent_run_readback_differs"},
                )
            if execution_events and tuple(stored_events[-len(execution_events) :]) != tuple(execution_events):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_event_suffix_mismatch"},
                )
            stored_checkpoint = await self._execution_run_store.latest_checkpoint(
                agent_run_id=execution_run.agent_run_id,
                include_interrupted=True,
            )
            if execution_checkpoints and stored_checkpoint != execution_checkpoints[-1]:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_checkpoint_readback_differs"},
                )
            if execution_checkpoints and not await self._execution_run_store.verify_checkpoint_projection(
                agent_run_id=execution_run.agent_run_id,
                checkpoint=execution_checkpoints[-1],
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "terminal_execution_checkpoint_projection_mismatch"},
                )
        return True


__all__ = ["StateCommands", "TerminalConversationWrite", "TerminalTraceWrite"]
