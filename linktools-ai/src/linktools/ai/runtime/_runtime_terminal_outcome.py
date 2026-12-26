#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local runtime terminal outcome settlement."""

import asyncio
from ._terminal_handoff import (
    _execution_error_code,
    _execution_error_details,
    _execution_error_diagnostics,
    _terminal_error_payload,
    _terminal_record,
)
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from linktools.core import environ
from ..agent import AgentBinding
from ._execution_payload import _materialize_execution_payloads
from ._execution_buffer import _ExecutionPayloadCapture
from ..core import (
    ExecutionEventType,
    ExecutionStatus,
    JsonValue,
    StopReason,
    ToolOperationStatus,
    UsageMetrics,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..storage import StoredPayload
from ..persistence.objects import ObjectKeyFactory, put_runtime_object, read_runtime_object
from ._tool import RuntimeToolOperationBridge
from ..persistence import PersistenceDomain
from ..persistence.repositories import ExecutionRepositoryImpl
from ..persistence.contracts import (
    RecoveryHandoffPhase,
    RecoveryConversationIntent,
    RecoveryTerminalHandoff,
    RecoveryTerminalOutcome,
)
from ..session import ConversationCursor
from ..execution import (
    ExecutionRecord,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    ResultRecord,
)
from ..persistence.runs import AgentRunCheckpoint, AgentRunRecord
from ..persistence.runs import ExecutionTerminalSealPlan, StateStepArchive

if TYPE_CHECKING:
    from ._local import LocalExecutionBackend

_logger = environ.get_logger("ai.runtime.local")


class _RuntimeTerminalOutcome:
    """Own runtime terminal outcomes and their durable settlement."""

    def __init__(self, backend: "LocalExecutionBackend") -> None:
        self._backend = backend

    async def commit_success(
        self,
        execution: ExecutionRecord,
        binding: AgentBinding,
        output: JsonValue,
        usage: UsageMetrics,
        agent_run_id: str,
        *,
        producer_generation: int | None = None,
        tool_operations: RuntimeToolOperationBridge | None = None,
    ) -> ExecutionRecord:
        owner = self._backend.turn_lifecycle.owners.get(execution.execution_id)
        capture = self._backend._owned_attempt_capture(execution)
        observed = None if owner is None else owner.observed
        same_attempt = (owner is not None and not owner.stopping
                        and producer_generation is not None and owner.producer_generation == producer_generation
                        and capture is not None and observed is not None and observed.value == capture.execution)
        repository = self._backend._execution.executions
        if same_attempt and owner.tool_admission is not None and owner.tool_terminal is not None:
            current = observed.value
        elif (same_attempt and type(repository) is ExecutionRepositoryImpl
                and self._backend._pending_turns.get(execution.execution_id, tenant_id=self._backend._tenant_id) is None):
            latest = await repository.get_observed(execution.execution_id, tenant_id=self._backend._tenant_id, previous=observed)
            current = None if latest is None else latest.value
        else:
            current = await self._backend.load_execution(execution.execution_id, tenant_id=self._backend._tenant_id)
        if current is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "successful_execution_commit", "reason": "execution_missing"},
            )
        if current.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            if producer_generation is not None:
                await self._backend._discard_terminal_producer_tail(
                    current, agent_run_id=agent_run_id, producer_generation=producer_generation,
                )
            return current
        if current.status is ExecutionStatus.RECOVERY_REQUIRED:
            return current
        output_payload = StoredPayload.inline_json(output)
        return await self.commit_terminal(
            current,
            ExecutionStatus.SUCCEEDED,
            output_payload,
            None,
            StopReason.END_TURN,
            binding=binding,
            agent_run_id=agent_run_id,
            usage=usage,
            producer_generation=producer_generation,
            # The terminal CAS validates this confirmed boundary or source read.
            observed_execution=current,
            tool_operations=tool_operations,
        )

    async def commit_failure(
        self,
        execution: ExecutionRecord,
        error: Exception,
        *,
        agent_run_id: str | None = None,
        producer_generation: int | None = None,
    ) -> ExecutionRecord:
        code = _execution_error_code(error)
        details = _execution_error_details(error)
        cancelled = code is ErrorCode.EXECUTION_CANCELLED
        return await self.commit_terminal(
            execution,
            ExecutionStatus.CANCELLED if cancelled else ExecutionStatus.FAILED,
            None,
            code.value,
            StopReason.CANCELLED if cancelled else StopReason.ERROR,
            agent_run_id=agent_run_id,
            producer_generation=producer_generation,
            safe_error_details=details,
            error_diagnostics=(
                None if cancelled else _execution_error_diagnostics(error)
            ),
        )

    async def commit_terminal(
        self,
        execution: ExecutionRecord,
        status: ExecutionStatus,
        output: "StoredPayload | None",
        error_code: str | None,
        stop_reason: StopReason,
        *,
        binding: AgentBinding | None = None,
        agent_run_id: str | None = None,
        usage: UsageMetrics | None = None,
        safe_error_details: Mapping[str, JsonValue] | None = None,
        error_diagnostics: ErrorDiagnostics | None = None,
        expected_cursor: ConversationCursor | None = None,
        conversation_agent_run: AgentRunRecord | None = None,
        conversation_checkpoint: AgentRunCheckpoint | None = None,
        recovery_checkpoint: ExecutionRecord | None = None,
        producer_generation: int | None = None,
        expected_revision: int | None = None,
        observed_execution: ExecutionRecord | None = None,
        tool_operations: RuntimeToolOperationBridge | None = None,
    ) -> ExecutionRecord:
        current = observed_execution
        if current is None:
            current = await self._backend.load_execution(
                execution.execution_id,
                tenant_id=self._backend._tenant_id,
            )
        if current is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_commit", "reason": "execution_missing"},
            )
        if expected_revision is not None and current.revision != expected_revision:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if current.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            return current
        if current.status is ExecutionStatus.RECOVERY_REQUIRED:
            return current
        owner = self._backend.turn_lifecycle.owners.get(current.execution_id)
        if owner is not None and owner.graph_turn is not None:
            if (owner.graph_turns is None or producer_generation is None or output is not None
                    or status not in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED} or not error_code):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            if current.status is ExecutionStatus.CANCELLING:
                status, error_code, error_diagnostics = ExecutionStatus.CANCELLED, ErrorCode.EXECUTION_CANCELLED.value, None
            return await self._backend.graph_execution.commit_error(
                current, status, usage or self._backend._captured_usage.get(current.execution_id, UsageMetrics()),
                turn=owner.graph_turn, turns=owner.graph_turns, producer_generation=producer_generation,
                error_code=error_code, safe_error_details=safe_error_details or {}, error_diagnostics=error_diagnostics,
                agent_run_id=agent_run_id,
            )
        turn_fence = self._backend._source_turn_fence(self._backend.turn_lifecycle.owners.get(current.execution_id))
        if turn_fence is not None and not self._backend.terminal_checkpoints.same_storage_group(
            current, status=status, agent_run_id=agent_run_id,
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH,
                          "An admitted source-owned turn cannot switch to split terminal publication")
        pending = self._backend._pending_turns.get(current.execution_id, tenant_id=self._backend._tenant_id)
        if pending is not None:
            await self._backend._pending_turns.settle(pending)
            coordinator = self._backend._pending_turns.coordination
            if pending.tool_operations and (status is ExecutionStatus.CANCELLED or any(
                value.status not in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}
                for value in pending.tool_operations.values()
            )):
                await self._backend.pending_execution_ops.promote_pending_execution(current.execution_id, allow_cancelled=True)
            if (status is ExecutionStatus.SUCCEEDED and coordinator is not None
                    and pending.coordination is not None
                    and await coordinator.promotion_requested(pending.coordination)):
                await self._backend.pending_execution_ops.promote_pending_execution(current.execution_id)
            async with pending.boundary:
                if self._backend._pending_turns.get(current.execution_id, tenant_id=self._backend._tenant_id) is pending:
                    return await self.commit_pending_terminal(
                        current, status, output, usage or self._backend._captured_usage.get(current.execution_id, UsageMetrics()),
                        agent_run_id, error_code=error_code, stop_reason=stop_reason,
                        safe_error_details=safe_error_details, error_diagnostics=error_diagnostics,
                        producer_generation=producer_generation,
                    )
            current = await self._backend.load_execution(current.execution_id, tenant_id=self._backend._tenant_id)
            if current is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_commit", "reason": "pending_execution_readback_missing"},
                )
        recovered = await self._backend._check_reconcile_tool_effects(
            current, producer_generation=producer_generation,
            tool_operations=tool_operations,
            terminal_details=safe_error_details if error_code == ErrorCode.TOOL_EFFECT_UNKNOWN.value else None,
        )
        if recovered is not None:
            return recovered
        if current.status is ExecutionStatus.CANCELLING:
            status = ExecutionStatus.CANCELLED
            output = None
            error_code = ErrorCode.EXECUTION_CANCELLED.value
            stop_reason = StopReason.CANCELLED
            error_diagnostics = None
        if status is not ExecutionStatus.FAILED and error_diagnostics is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_commit", "reason": "diagnostics_supplied_for_nonfailure"},
            )
        now = datetime.now(timezone.utc)
        captured_usage = usage or self._backend._captured_usage.get(
            execution.execution_id, UsageMetrics()
        )
        if status is ExecutionStatus.SUCCEEDED:
            if binding is None or output is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_commit", "reason": "successful_output_or_binding_missing"},
                )
        elif output is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_commit", "reason": "unsuccessful_execution_has_output"},
            )
        if recovery_checkpoint is None:
            recovery_checkpoint = current if current.recovery is not None else None
            if recovery_checkpoint is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_commit", "reason": "recovery_checkpoint_missing"},
                )
            if (
                recovery_checkpoint.recovery.handoff_phase is RecoveryHandoffPhase.NONE
                and self._backend.terminal_checkpoints.same_storage_group(
                    current,
                    status=status,
                    agent_run_id=agent_run_id,
                )
            ):
                try:
                    return await self._backend.terminal_checkpoints.commit_same_group_recovery(
                        current,
                        recovery_checkpoint,
                        status=status,
                        output=output,
                        error_code=error_code,
                        stop_reason=stop_reason,
                        binding=binding,
                        agent_run_id=agent_run_id,
                        usage=captured_usage,
                        safe_error_details=safe_error_details,
                        error_diagnostics=error_diagnostics,
                        producer_generation=producer_generation,
                    )
                except AIError as error:
                    if (error.code is not ErrorCode.EXECUTION_RESULT_CONFLICT
                            or current.status is not ExecutionStatus.STARTED
                            or status is not ExecutionStatus.CANCELLED
                            or expected_revision is not None):
                        raise
                    observed = await self._backend.load_execution(current.execution_id, tenant_id=self._backend._tenant_id)
                    if observed is None or observed.status is not ExecutionStatus.CANCELLING:
                        raise
                    # The cancellation checkpoint can consume the audit prefix
                    # while the stopped producer prepares its terminal trace.
                    # Rebuild only after that source transition rejected the
                    # uncommitted terminal; an unknown receipt is never retried.
                    return await self.commit_terminal(
                        observed, status, output, error_code, stop_reason,
                        binding=binding, agent_run_id=agent_run_id, usage=captured_usage,
                        safe_error_details=safe_error_details, error_diagnostics=error_diagnostics,
                        producer_generation=producer_generation, observed_execution=observed,
                    )
            if recovery_checkpoint.recovery.handoff_phase is RecoveryHandoffPhase.NONE:
                if status is ExecutionStatus.SUCCEEDED and agent_run_id is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_commit", "reason": "successful_agent_run_missing"},
                    )
                captured_checkpoint = None
                if self._backend._execution_buffer is not None:
                    checkpoint_payload = None
                    if (agent_run_id is not None and producer_generation is not None
                            and not self._backend._execution_buffer.rejection_settled(current.execution_id)
                            and not self._backend._agent_run_lifecycle.trace_buffer_failure_settled(
                                agent_run_id, execution_id=current.execution_id,
                                producer_generation=producer_generation)):
                        checkpoint_payload = await self._backend._agent_run_lifecycle.capture_agent_run_checkpoint_payload(
                            agent_run_id, execution_id=current.execution_id,
                            producer_generation=producer_generation, include_interrupted=True,
                        )
                    candidate = ExecutionTerminalCommit(
                        current.revision, current.event_seq,
                        _terminal_record(current, status, now, error_code=error_code,
                            safe_error_details=safe_error_details, error_diagnostics=error_diagnostics),
                        ResultRecord(output, stop_reason, captured_usage, now),
                        ExecutionEventType.EXECUTION_SUCCEEDED if status is ExecutionStatus.SUCCEEDED
                        else ExecutionEventType.EXECUTION_CANCELLED if status is ExecutionStatus.CANCELLED
                        else ExecutionEventType.EXECUTION_FAILED,
                        {"agent_run_id": agent_run_id} if status is ExecutionStatus.SUCCEEDED
                        else _terminal_error_payload(error_code, safe_error_details or {}, error_diagnostics),
                        producer_generation=producer_generation,
                    )
                    async with self._backend.publication.lock(current.execution_id):
                        selected, selected_checkpoint, _ids = await self._backend.publication.prepare_terminal_payload(
                            current, candidate, checkpoint_payload=checkpoint_payload,
                        )
                    output = selected.result.output
                    if selected_checkpoint is not None:
                        if agent_run_id is None or producer_generation is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "terminal_commit", "reason": "selected_checkpoint_owner_or_generation_missing"},
                            )
                        captured_checkpoint = await self._backend._agent_run_lifecycle.decode_agent_run_checkpoint_payload(
                            selected_checkpoint, agent_run_id=agent_run_id, producer_generation=producer_generation,
                        )
                if agent_run_id is not None:
                    rejected_trace = (
                        status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}
                        and producer_generation is not None
                        and self._backend._agent_run_lifecycle.trace_buffer_failure_settled(
                            agent_run_id, execution_id=current.execution_id,
                            producer_generation=producer_generation,
                        )
                    )
                    rejected_payload = (self._backend._execution_buffer is not None
                        and self._backend._execution_buffer.rejection_settled(current.execution_id)
                        and captured_checkpoint is None)
                    if (not rejected_trace and not rejected_payload
                            and (current.conversation or current.restart_checkpoints or current.durable_trace)):
                        await self._backend._agent_run_lifecycle.checkpoint_persistence.materialize_recovery_checkpoint(
                            agent_run_id=agent_run_id,
                            require_complete=status is ExecutionStatus.SUCCEEDED,
                            captured=captured_checkpoint,
                        )
                    if (current.conversation and status is ExecutionStatus.SUCCEEDED
                            and (current.session_id is not None
                                 or not current.restart_checkpoints and not current.durable_trace)):
                        # A split-route handoff references the independent Conversation owner.
                        # Publish it before PREPARED so a cold worker never needs staging.
                        await self._backend._run_store.materialize_conversation(agent_run_id=agent_run_id)
                    if producer_generation is not None and not rejected_trace:
                        await self._backend._agent_run_lifecycle.flush_execution_projection(
                            agent_run_id, execution_id=current.execution_id,
                            producer_generation=producer_generation,
                        )
                handoff_output = output
                source_domain = None
                if output is not None and output.kind == "object":
                    if self._backend._execution_objects_durable:
                        source_domain = PersistenceDomain.EXECUTION
                    else:
                        reference = output.ref
                        if reference is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "terminal_commit", "reason": "output_archive_reference_missing"},
                            )
                        content = await read_runtime_object(
                            self._backend._execution_objects, reference
                        )
                        handoff_output = StoredPayload.object(
                            await put_runtime_object(
                                self._backend._checkpoint_objects,
                                ObjectKeyFactory(self._backend._namespace),
                                PersistenceDomain.CHECKPOINT,
                                self._backend._tenant_id,
                                content,
                            )
                        )
                        source_domain = PersistenceDomain.CHECKPOINT
                conversation = None
                if (
                    current.conversation
                    and status is ExecutionStatus.SUCCEEDED
                    and current.session_id is not None
                    and agent_run_id is not None
                ):
                    session = await self._backend._load_session(
                        current.session_id,
                        tenant_id=self._backend._tenant_id,
                    )
                    if session is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "terminal_commit", "reason": "conversation_session_missing"},
                        )
                    history_id = session.history_id or (
                        None if session.continuation is None else session.continuation.history_id
                    )
                    archive = self._backend._get_run_store(PersistenceDomain.CONVERSATION)
                    if history_id is None or not isinstance(archive, StateStepArchive):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "terminal_commit", "reason": "conversation_history_id_or_archive_invalid"},
                        )
                    message_count = await archive.committed_session_message_count(
                        history_id, agent_run_id=agent_run_id, tenant_id=self._backend._tenant_id,
                    )
                    checkpoint_sequence = await archive.latest_checkpoint_sequence(agent_run_id=agent_run_id)
                    stored_checkpoint = await archive.checkpoint_at_sequence(
                        agent_run_id=agent_run_id, checkpoint_sequence=checkpoint_sequence,
                    )
                    conversation = RecoveryConversationIntent(
                        current.session_id,
                        await self._backend._expected_session_cursor(current),
                        ConversationCursor(
                            agent_run_id, history_id=history_id, message_count=message_count,
                            checkpoint_sequence=checkpoint_sequence,
                            projection_digest=stored_checkpoint.projection_digest,
                        ),
                    )
                terminal_event_type = (
                    ExecutionEventType.EXECUTION_SUCCEEDED
                    if status is ExecutionStatus.SUCCEEDED
                    else ExecutionEventType.EXECUTION_CANCELLED
                    if status is ExecutionStatus.CANCELLED
                    else ExecutionEventType.EXECUTION_FAILED
                )
                handoff = RecoveryTerminalHandoff(
                    RecoveryTerminalOutcome(
                        terminal_status=status,
                        error_code=error_code,
                        safe_error_details=safe_error_details or {},
                        stop_reason=stop_reason,
                        output=handoff_output,
                        object_source_domain=source_domain,
                        usage=captured_usage,
                        terminal_event_type=terminal_event_type,
                        terminal_event_payload=(
                            {"agent_run_id": agent_run_id}
                            if status is ExecutionStatus.SUCCEEDED
                            and agent_run_id is not None
                            else _terminal_error_payload(
                                error_code,
                                safe_error_details or {},
                                error_diagnostics,
                            )
                        ),
                        result_created_at=now,
                        error_diagnostics=error_diagnostics,
                    ),
                    agent_run_id or recovery_checkpoint.recovery.agent_run_id,
                    conversation,
                )
                prepared = replace(recovery_checkpoint, recovery=replace(recovery_checkpoint.recovery, handoff_phase=RecoveryHandoffPhase.PREPARED, terminal_handoff=handoff, pending_tools=None) , revision=recovery_checkpoint.revision + 1, updated_at=now)
                try:
                    if producer_generation is not None:
                        recovery_checkpoint = await self._backend._runtime_commands.start_commands.commit_recovery_handoff(
                            prepared,
                            expected_revision=recovery_checkpoint.revision,
                            producer_generation=producer_generation,
                        )
                    else:
                        recovery_checkpoint = await self._backend._execution.executions.compare_and_swap(
                            current.execution_id,
                            tenant_id=self._backend._tenant_id,
                            expected_revision=recovery_checkpoint.revision,
                            next_record=prepared,
                        )
                except AIError as error:
                    if error.code is not ErrorCode.STORAGE_CONFLICT:
                        raise
                    recovery_checkpoint = await self._backend._execution.executions.get_recovery(
                        current.execution_id,
                        tenant_id=self._backend._tenant_id,
                    )
                    if recovery_checkpoint is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "terminal_commit", "reason": "recovery_checkpoint_readback_missing"},
                        )
                _logger.info(
                    "recovery handoff prepared: execution=%s agent_run=%s",
                    current.execution_id,
                    agent_run_id,
                )
            return await self._backend.terminal_handoff.reconcile(recovery_checkpoint)
        await self._backend.verify_terminal_projection(
            current,
            status,
            agent_run_id if status is ExecutionStatus.SUCCEEDED else None,
        )
        terminal = _terminal_record(
            current,
            status,
            now,
            error_code=error_code,
            safe_error_details=safe_error_details,
            error_diagnostics=error_diagnostics,
        )
        terminal_commit = ExecutionTerminalCommit(
            current.revision,
            current.event_seq,
            terminal,
            ResultRecord(
                output if status is ExecutionStatus.SUCCEEDED else None,
                stop_reason,
                captured_usage,
                now,
            ),
            (
                ExecutionEventType.EXECUTION_SUCCEEDED
                if status is ExecutionStatus.SUCCEEDED
                else ExecutionEventType.EXECUTION_CANCELLED
                if status is ExecutionStatus.CANCELLED
                else ExecutionEventType.EXECUTION_FAILED
            ),
            (
                {"agent_run_id": agent_run_id}
                if status is ExecutionStatus.SUCCEEDED and agent_run_id is not None
                else _terminal_error_payload(
                    error_code,
                    safe_error_details or {},
                    error_diagnostics,
                )
            ),
        )
        terminal_commit = replace(terminal_commit, producer_generation=producer_generation)

        async def publish_terminal(committed: ExecutionTerminalCommitResult) -> None:
            self._backend.publication.publish_terminal(
                current.execution_id,
                event_type=terminal_commit.terminal_event_type,
                payload=dict(terminal_commit.terminal_event_payload),
                durable_seq=committed.execution.event_seq,
            )

        committed = await self._backend.terminal_checkpoints.commit(
            current,
            terminal_commit,
            agent_run_id=agent_run_id,
            handoff=publish_terminal,
            expected_cursor=expected_cursor,
            conversation_agent_run=conversation_agent_run,
            conversation_checkpoint=conversation_checkpoint,
        )
        _logger.info(
            "execution terminal committed: execution=%s status=%s",
            current.execution_id,
            status.value,
        )
        return committed.execution

    async def commit_pending_terminal(
        self, current: ExecutionRecord, status: ExecutionStatus, output: StoredPayload | None,
        usage: UsageMetrics, agent_run_id: str | None, *, error_code: str | None,
        stop_reason: StopReason, safe_error_details: Mapping[str, JsonValue] | None,
        error_diagnostics: ErrorDiagnostics | None, producer_generation: int | None,
    ) -> ExecutionRecord:
        turn = self._backend._pending_turns.get(current.execution_id, tenant_id=self._backend._tenant_id)
        if turn is None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        successful = status is ExecutionStatus.SUCCEEDED
        tool_operations = tuple(turn.tool_operations.values())
        run = checkpoint = None
        checkpoint_payload = None
        if successful:
            if output is None or agent_run_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "pending_terminal_commit", "reason": "successful_output_or_agent_run_missing"},
                )
            checkpoint = await self._backend._run_store.conversation_checkpoint(agent_run_id=agent_run_id)
            if self._backend._execution_buffer is None:
                run = await self._backend._run_store.get_agent_run(agent_run_id=agent_run_id)
                if run is None or checkpoint is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "pending_terminal_commit", "reason": "agent_run_or_checkpoint_missing"},
                    )
            else:
                if producer_generation is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "pending_terminal_commit", "reason": "producer_generation_missing"},
                    )
                checkpoint_payload = await self._backend._agent_run_lifecycle.capture_agent_run_checkpoint_payload(
                    agent_run_id, execution_id=current.execution_id, producer_generation=producer_generation,
                )
        elif output is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "pending_terminal_commit", "reason": "unsuccessful_execution_has_output"},
            )
        history_id = None if turn.session is None else turn.session.history_id or (
            None if turn.session.continuation is None else turn.session.continuation.history_id
        )
        await self._backend.pending_execution_ops.check_pending_lease(turn, allow_cancelled=not successful)
        now = datetime.now(timezone.utc)
        terminal = replace(
            _terminal_record(current, status, now, error_code=error_code,
                             safe_error_details=safe_error_details, error_diagnostics=error_diagnostics),
            conversation_agent_run_id=agent_run_id if successful and turn.session is not None else None,
        )
        commit = ExecutionTerminalCommit(
            current.revision, current.event_seq, terminal,
            ResultRecord(output, stop_reason, usage, now),
            (ExecutionEventType.EXECUTION_SUCCEEDED if successful else
             ExecutionEventType.EXECUTION_CANCELLED if status is ExecutionStatus.CANCELLED else
             ExecutionEventType.EXECUTION_FAILED),
            {"agent_run_id": agent_run_id} if successful else _terminal_error_payload(
                error_code, safe_error_details or {}, error_diagnostics,
            ),
            producer_generation=producer_generation,
        )
        reservation = turn.reservation
        async with self._backend.publication.lock(current.execution_id):
            pending_audit = tuple(self._backend.publication.pending_events.get(current.execution_id, ()))
            payload_ids: tuple[str, ...] = ()
            if self._backend._execution_buffer is not None:
                await self._backend._execution_buffer.append(_ExecutionPayloadCapture(
                    terminal, reservation, commit, pending_audit, checkpoint_payload,
                ))
                captured, payload_ids = await self._backend._execution_buffer.read(current.execution_id)
                if captured.terminal is None or captured.reservation is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "pending_terminal_commit", "reason": "captured_result_or_reservation_missing"},
                    )
                commit, reservation, pending_audit = captured.terminal, captured.reservation, captured.audit_events
                if successful:
                    if captured.checkpoint_payload is None or agent_run_id is None or producer_generation is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "pending_terminal_commit", "reason": "captured_checkpoint_or_producer_missing"},
                        )
                    run, captured_checkpoint = await self._backend._agent_run_lifecycle.decode_agent_run_checkpoint_payload(
                        captured.checkpoint_payload, agent_run_id=agent_run_id, producer_generation=producer_generation,
                    )
                    checkpoint = (None if captured_checkpoint is None else replace(captured_checkpoint,
                        context_messages=None if checkpoint is None else checkpoint.context_messages))
                    if checkpoint is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "pending_terminal_commit", "reason": "captured_checkpoint_missing"},
                        )
        context = await self._backend.load_input_context(commit.execution.input_context)
        if context is None and successful:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "pending_terminal_commit", "reason": "successful_execution_context_missing"},
            )
        terminal = await _materialize_execution_payloads(
            commit.execution, input_materializer=self._backend._input_materializer,
            tenant_id=self._backend._tenant_id,
        )
        reservation = replace(reservation, execution=replace(
            reservation.execution, stored_user_input=terminal.stored_user_input,
            repository_instructions=terminal.repository_instructions,
        ))
        output = commit.result.output
        prepared_context = None if context is None else await self._backend._context_archive.prepare(context,
            history_root=turn.history_root, history_digest=turn.history_digest)
        commit = replace(commit,
            execution=replace(terminal, input_context=None if prepared_context is None else prepared_context.reference),
            result=replace(commit.result, output=output),
        )
        plan: ExecutionTerminalSealPlan | None = None
        try:
            if current.durable_trace:
                async def prepare_trace() -> ExecutionTerminalSealPlan:
                    return await self._backend._agent_run_lifecycle.prepare_execution_terminal_seal(
                        execution_id=current.execution_id,
                        agent_run_ids=() if agent_run_id is None else (agent_run_id,),
                        binding_digest=current.binding_digest,
                    )

                try:
                    plan = await prepare_trace()
                except Exception as trace_error:
                    if (successful or agent_run_id is None or producer_generation is None
                            or not await self._backend._agent_run_lifecycle.settle_trace_buffer_failure(
                                agent_run_id, execution_id=current.execution_id,
                                producer_generation=producer_generation, error=trace_error,
                            )):
                        raise
                    plan = await prepare_trace()
            await self._backend.pending_execution_ops.check_pending_lease(turn, allow_cancelled=not successful)
            if self._backend._execution_buffer is not None:
                self._backend._execution_buffer.seal(current.execution_id, payload_ids)
            turn.begin_commit()
        except BaseException:
            if plan is not None:
                await self._backend._agent_run_lifecycle.discard_execution_terminal_seal(plan)
            raise

        async def accept(committed: ExecutionTerminalCommitResult) -> bool:
            if committed.execution.execution_id != current.execution_id:
                # The canonical request belongs to another turn: this exact
                # source batch did not publish. Keep its local owner until the
                # stopped worker has released its claim and staging.
                if plan is not None:
                    await self._backend._agent_run_lifecycle.discard_execution_terminal_seal(plan)
                if self._backend._execution_buffer is not None:
                    self._backend._execution_buffer.reject_source(current.execution_id, payload_ids)
                turn.committing = False
                turn.uncertain = False
                turn.reconcile = None
                failure = AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                self._backend._pending_turns.fail(turn, failure)
                if not self._backend.worker_installed(current.execution_id):
                    self._backend._record_worker_failure(current.execution_id, failure)
                    cleanup = asyncio.create_task(self._backend.pending_execution_ops.cleanup_failed_pending_turn(turn))
                    self._backend._track_checkpoint_task(cleanup, "pending_release")
                return False
            turn.confirm(committed)
            turn.uncertain = False
            turn.failure = None
            self._backend._worker_failures.pop(current.execution_id, None)
            self._backend._pending_turns.release(turn)
            if self._backend._execution_buffer is not None:
                self._backend._execution_buffer.confirm(current.execution_id, payload_ids)
            if plan is not None:
                try:
                    await self._backend._agent_run_lifecycle.finalize_execution_terminal_seal(plan)
                except BaseException:
                    _logger.error("pending Trace finalization failed after source confirmation: execution=%s",
                                  current.execution_id, exc_info=True)
                    try:
                        await self._backend._agent_run_lifecycle.reconcile_execution_terminal_seal(plan)
                    except BaseException:
                        _logger.error("pending Trace cleanup remains unsettled: execution=%s",
                                      current.execution_id, exc_info=True)
            async with self._backend.publication.lock(current.execution_id):
                audit_tail = self._backend.publication.pending_events.get(current.execution_id)
                if audit_tail is not None:
                    del audit_tail[:len(pending_audit)]
                    if not audit_tail:
                        self._backend.publication.pending_events.pop(current.execution_id, None)
            if self._backend._execution_buffer is not None:
                await self._backend._execution_buffer.release(current.execution_id)
            self._backend.publication.confirm_committed(
                current.execution_id, pending_count=len(pending_audit) + 1,
                durable_seq=committed.execution.event_seq,
            )
            self._backend.publication.publish_terminal(
                current.execution_id, event_type=commit.terminal_event_type,
                payload=dict(commit.terminal_event_payload), durable_seq=committed.execution.event_seq,
            )
            await self._backend.terminal_checkpoints.record_committed(committed, session_id=current.session_id)
            return True

        async def confirm() -> None:
            committed = await self._backend._runtime_commands.pending_commands.read_pending_turn(
                reservation, expected_session=turn.session, tool_operations=tool_operations,
            )
            if committed is None:
                # Absence does not prove rollback of the original unknown attempt.
                raise turn.failure or AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "turn_publication_readback"})
            if (committed.execution.execution_id == current.execution_id
                    and producer_generation is not None and plan is None):
                await self._backend._discard_terminal_producer_tail(
                    committed.execution, agent_run_id=agent_run_id,
                    producer_generation=producer_generation,
                )
            await accept(committed)

        turn.reconcile = lambda: self._backend.pending_execution_ops.reconcile_pending_boundary(turn, confirm)

        async def commit_owned() -> ExecutionTerminalCommitResult:
            committed = await self._backend._runtime_commands.pending_commands.commit_pending_turn(
                reservation, commit, expected_session=turn.session,
                context_write=None if prepared_context is None else (prepared_context.archive, prepared_context.records),
                capability_run_id=agent_run_id,
                next_cursor=None if turn.session is None or not successful else ConversationCursor(agent_run_id, history_id=history_id),
                conversation_agent_run=(run if current.conversation and (turn.session is not None
                    or not current.restart_checkpoints and not current.durable_trace) else None),
                conversation_checkpoint=(checkpoint if current.conversation and (turn.session is not None
                    or not current.restart_checkpoints and not current.durable_trace) else None),
                execution_projections=() if plan is None else plan.projections,
                audit_events=pending_audit, tool_operations=tool_operations,
                include_publication=True,
                authority=(None if self._backend._pending_turns.coordination is None else
                           self._backend._pending_turns.coordination.execution_authority(turn.coordination)),
            )
            if not await accept(committed):
                assert turn.failure is not None
                raise turn.failure
            return committed

        task = asyncio.create_task(commit_owned(), name=f"ai-terminal-boundary-{current.execution_id}")
        committed, cancellation = await self._backend._await_checkpoint_task(
            task, label="terminal", execution_id=current.execution_id,
        )
        if cancellation is not None:
            raise cancellation
        return committed.execution
