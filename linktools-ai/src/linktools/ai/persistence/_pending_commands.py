#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pending execution admission and terminal publication commands."""

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4
from ..core import (
    ExecutionLineageKind,
    ExecutionStatus,
    IdempotencyStatus,
    ToolOperationStatus,
    agent_run_id,
)
from ..errors import AIError, ErrorCode
from ..storage import sql_observation_phase
from ._archive import ContentArchive, PreparedArchive
from .contracts import (
    AgentAttemptClaim,
    ConversationCursor,
    ExecutionEventAppend,
    ExecutionRecord,
    ExecutionRepository,
    ExecutionStartClaim,
    ExecutionStartReservation,
    ExecutionTerminalPublication,
    RuntimePayloadRef,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    ExecutionRecoveryDetail,
    ExecutionRecoveryState,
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
from ._model_interaction_store import ModelInteractionStateStepArchive
from ._conversation_repositories import (
    ConversationHistoryRepositoryImpl,
    SessionRepositoryImpl,
)
from ._checkpoint_repositories import ToolRepositoryImpl
from ._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
)
from ._step_projection_contracts import PreparedExecutionProjection
from ._step_archive import StateStepArchive
from ._repository_common import (
    dedupe_stores as _dedupe_stores,
    same_group as _same_group,
)
from ._start_commands import StartStateCommands
from ._command_support import commit_or_raise
from .state import (
    Observed,
    GroupRecordReader,
    StateGroupTransaction,
    StateStore,
    StateTransaction,
)
from ._conversation_checkpoints import ConversationCheckpointCommands, _timeline_turn_message_range

if TYPE_CHECKING:
    from ._execution_authority import ExecutionAuthority
    from .capabilities import RuntimeCapabilityWrites


class PendingTurnStateCommands:
    """Own pending execution publication, promotion and the exact readback contract."""

    def __init__(
        self, execution: ExecutionRepository, *, namespace: str,
        conversation: SessionRepository | None,
        conversation_run_store: StateStepArchive | None, execution_run_store: StateStepArchive | None,
        tools: object | None, background_tasks: "set[asyncio.Task[object]]",
        capability_writes: "RuntimeCapabilityWrites | None", start_commands: StartStateCommands,
        conversation_checkpoints: ConversationCheckpointCommands,
    ) -> None:
        self._execution = execution
        self._namespace = namespace
        self._tenant_id = execution.tenant_id
        self._conversation = conversation
        self._conversation_run_store = conversation_run_store
        self._execution_run_store = execution_run_store
        self._tools = tools
        self._background_tasks = background_tasks
        self._capability_writes = capability_writes
        self.start_commands = start_commands
        self.conversation_checkpoints = conversation_checkpoints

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
            if self._conversation is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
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
                        or self.conversation_checkpoints.history_repository is None):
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
            assert next_cursor is not None and self.conversation_checkpoints.history_repository is not None
            _checkpoint, prepared, history = await self.conversation_checkpoints.prepare_checkpoint(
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
                and isinstance(self.conversation_checkpoints.history_repository, ConversationHistoryRepositoryImpl)):
            entries = [
                (repository.state_store, repository.pending_turn_record_keys(reservation)),
                (self._conversation.state_store, (self._conversation.session_record_key(expected_session.session_id),
                 self.conversation_checkpoints.history_repository.history_record_key(expected_session.history_id))),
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
                    assert history is not None and self.conversation_checkpoints.history_repository is not None
                    current_history = await self.conversation_checkpoints.history_repository.get_in_transaction(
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
                    final_cursor = self.conversation_checkpoints.pin_cursor(final_cursor, prepared[0], sequence)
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
                    await self.conversation_checkpoints.confirm_context(archive, final_cursor, prepared[0])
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

__all__ = ["PendingTurnStateCommands"]
