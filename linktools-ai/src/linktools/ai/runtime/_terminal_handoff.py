#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable terminal handoff reconciliation and terminal outcome construction."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from typing import Protocol

from linktools.core import environ
from pydantic import ValidationError

from ..core import (
    ExecutionEventType,
    ExecutionStatus,
    IdempotencyStatus,
    JsonValue,
    ResourceKind,
    SessionStatus,
    StopReason,
    agent_run_id as make_agent_run_id,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..storage import (
    ObjectStore,
    StoredPayload,
)
from ._execution import _require_atomic_execution_trace
from ..persistence.objects import ObjectKeyFactory, put_runtime_object, read_runtime_object
from ..persistence import PersistenceDomain
from ..persistence.commands import StateCommands
from ..persistence.contracts import (
    ExecutionRepositories,
    RecoveryHandoffPhase,
    RecoveryTerminalHandoff,
    RecoveryTerminalOutcome,
    SessionRepository,
)
from ..session import ConversationCursor, SessionRecord
from ..execution import (
    ExecutionRecord,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    IdempotencyRecord,
    ResultRecord,
)
from ..persistence.runs import (
    AgentRunCheckpoint, AgentRunRecord, AgentRunStore, OfficialStepReader, RuntimeAgentRunStore,
)

_logger = environ.get_logger("ai.runtime.local")


class _TerminalHandoffPort(Protocol):
    """Backend-owned resources and operations needed by terminal recovery."""

    _execution: ExecutionRepositories
    _execution_objects: ObjectStore
    _checkpoint_objects: ObjectStore
    _run_store: RuntimeAgentRunStore
    _run_stores: Mapping[PersistenceDomain, AgentRunStore | OfficialStepReader]
    _agent_run_lifecycle: RuntimeAgentRunStore
    _runtime_commands: StateCommands
    _execution_trace_atomic: bool
    _conversation_durable: bool
    _namespace: str
    _tenant_id: str

    async def load_execution(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> ExecutionRecord | None:
        ...

    def _legacy_sessions(self) -> SessionRepository:
        ...

    async def _load_session(self, session_id: str, *, tenant_id: str) -> SessionRecord | None:
        ...

    async def _ensure_recovery_idempotency(
        self,
        execution: ExecutionRecord,
        *,
        expected_status: IdempotencyStatus,
    ) -> IdempotencyRecord:
        ...

    def _publish_terminal_event(
        self,
        execution_id: str,
        *,
        event_type: ExecutionEventType,
        payload: JsonValue,
        durable_seq: int,
    ) -> None:
        ...

    async def _commit_execution_terminal_checkpoint(
        self,
        current: ExecutionRecord,
        commit: ExecutionTerminalCommit,
        *,
        agent_run_id: str | None,
        handoff: Callable[[ExecutionTerminalCommitResult], Awaitable[ExecutionRecord | None]] | None = None,
        expected_cursor: ConversationCursor | None = None,
        conversation_agent_run: AgentRunRecord | None = None,
        conversation_checkpoint: AgentRunCheckpoint | None = None,
        conversation_message_range: tuple[int, int] | None = None,
    ) -> ExecutionTerminalCommitResult:
        ...

    async def verify_terminal_projection(
        self, execution: ExecutionRecord, status: ExecutionStatus, agent_run_id: "str | None"
    ) -> None:
        ...


class _TerminalHandoffCoordinator:
    """Reconcile and complete the durable terminal handoff without owning a worker."""

    def __init__(self, port: _TerminalHandoffPort) -> None:
        self._port = port

    async def _validate_handoff_output(self, outcome: RecoveryTerminalOutcome) -> None:
        output = outcome.output
        if output is None:
            return
        if output.kind == "inline":
            output.decode()
            return
        source = outcome.object_source_domain
        reference = output.ref
        if source is None or reference is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff", "reason": "output_archive_or_reference_missing"},
            )
        store = (
            self._port._checkpoint_objects
            if source is PersistenceDomain.CHECKPOINT
            else self._port._execution_objects
        )
        await read_runtime_object(store, reference)

    async def reconcile(
        self, checkpoint: ExecutionRecord
    ) -> ExecutionRecord:
        _require_atomic_execution_trace(checkpoint.durable_trace, self._port._execution_trace_atomic)
        handoff = checkpoint.recovery.terminal_handoff
        if handoff is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "execution_terminal_recovery", "reason": "terminal_handoff_missing"},
            )
        outcome = handoff.outcome
        if outcome.terminal_status in {
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        } and (handoff.conversation is not None or outcome.output is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff", "reason": "unsuccessful_handoff_has_output_or_conversation"},
            )
        execution = await self._port.load_execution(
            checkpoint.execution_id,
            tenant_id=self._port._tenant_id,
        )
        if execution is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff", "reason": "execution_missing"},
            )
        if handoff.source_agent_run_id is not None:
            self._port._run_store.bind_execution_persistence(
                handoff.source_agent_run_id, conversation=execution.conversation,
                restart_checkpoints=execution.restart_checkpoints,
                durable_trace=execution.durable_trace,
            )
        if (
            execution.status
            in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }
            and execution.status is not outcome.terminal_status
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff", "reason": "execution_terminal_status_mismatch"},
            )
        if checkpoint.recovery.handoff_phase is RecoveryHandoffPhase.COMPLETED:
            await self._validate_committed_handoff(checkpoint)
            if execution.session_id is not None and execution.conversation:
                result = await self._port._execution.executions.get_result(
                    execution.execution_id, tenant_id=self._port._tenant_id,
                )
                await self._port._runtime_commands.verify_conversation_turn(execution, result)
            return execution
        if checkpoint.recovery.handoff_phase is RecoveryHandoffPhase.PREPARED:
            if outcome.terminal_status is ExecutionStatus.SUCCEEDED:
                if execution.conversation and execution.session_id is not None and handoff.conversation is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_handoff", "reason": "conversation_intent_missing"},
                    )
                if handoff.source_agent_run_id is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_handoff", "reason": "source_agent_run_missing"},
                    )
                if execution.durable_trace and execution.status is not ExecutionStatus.SUCCEEDED:
                    await self._port._agent_run_lifecycle.materialize_from_recovery(
                        target=PersistenceDomain.TRACE,
                        agent_run_id=handoff.source_agent_run_id,
                        execution_id=checkpoint.execution_id,
                    )
                if execution.conversation or execution.restart_checkpoints or execution.durable_trace:
                    checkpoint_domain = (
                        PersistenceDomain.TRACE
                        if execution.durable_trace
                        else (PersistenceDomain.CHECKPOINT if execution.restart_checkpoints
                              else PersistenceDomain.CONVERSATION)
                    )
                    agent_run_checkpoint = await self._port._run_stores[checkpoint_domain].latest_checkpoint(
                        agent_run_id=handoff.source_agent_run_id,
                    )
                    if (
                        agent_run_checkpoint is None
                        or agent_run_checkpoint.state != "complete"
                    ):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "terminal_handoff", "reason": "completed_agent_run_checkpoint_missing"},
                        )
                if outcome.output is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_handoff", "reason": "successful_output_missing"},
                    )
                await self._validate_handoff_output(outcome)
                if execution.status is ExecutionStatus.CANCELLING:
                    checkpoint = await self._rewrite_prepared_success_handoff(
                        checkpoint,
                        target_status=ExecutionStatus.CANCELLED,
                        error_code=ErrorCode.EXECUTION_CANCELLED.value,
                        stop_reason=StopReason.CANCELLED,
                    )
                    return await self.reconcile(checkpoint)
                if execution.status is ExecutionStatus.STARTED:
                    execution = await self._claim_session_or_recovery_finalizing(
                        execution
                    )
                if execution.status is ExecutionStatus.CANCELLING:
                    checkpoint = await self._rewrite_prepared_success_handoff(
                        checkpoint,
                        target_status=ExecutionStatus.CANCELLED,
                        error_code=ErrorCode.EXECUTION_CANCELLED.value,
                        stop_reason=StopReason.CANCELLED,
                    )
                    return await self.reconcile(checkpoint)
                allowed_statuses = {
                    ExecutionStatus.STARTED,
                    ExecutionStatus.FINALIZING,
                    ExecutionStatus.SUCCEEDED,
                }
                if execution.status not in allowed_statuses:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_handoff", "reason": "execution_not_eligible_for_unsuccessful_terminal"},
                    )
            elif outcome.output is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_handoff", "reason": "unsuccessful_handoff_has_output"},
                )
            try:
                await self._resolve_handoff_conversation(checkpoint, handoff)
            except AIError as error:
                if error.code is not ErrorCode.SESSION_CONFLICT:
                    raise
                checkpoint = await self._rewrite_prepared_success_handoff(
                    checkpoint,
                    target_status=ExecutionStatus.FAILED,
                    error_code=error.code.value,
                    stop_reason=StopReason.ERROR,
                    error_diagnostics=_execution_error_diagnostics(error),
                )
                return await self.reconcile(checkpoint)

            async def finish_handoff(execution: ExecutionRecord) -> ExecutionRecord:
                await self._validate_committed_handoff(checkpoint)
                if execution.session_id is not None:
                    try:
                        if execution.conversation and execution.status is not ExecutionStatus.SUCCEEDED:
                            await self._port._runtime_commands.finish_conversation_turn(execution, execution.result)
                        else:
                            await self._port._legacy_sessions().release_execution(
                                execution.session_id,
                                tenant_id=self._port._tenant_id,
                                execution_id=execution.execution_id,
                                history_unavailable=execution.invalidates_session_history,
                                require_turn_commit=execution.conversation,
                            )
                    except AIError as error:
                        if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                            raise
                        # Execution is already durable here. An unconfirmed
                        # Conversation must keep the handoff PREPARED, not turn
                        # this into a retry of the Execution terminal write.
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"phase": "split_conversation_unconfirmed",
                                          "execution_id": execution.execution_id},
                        ) from error
                completed = await self.complete(execution)
                self._port._publish_terminal_event(
                    execution.execution_id,
                    event_type=outcome.terminal_event_type,
                    payload=dict(outcome.terminal_event_payload),
                    durable_seq=completed.event_seq,
                )
                return completed

            execution = await self._commit_reconciled_terminal(
                checkpoint, finish=finish_handoff,
            )
            _logger.info(
                "recovery handoff completed: execution=%s",
                checkpoint.execution_id,
            )
            return execution
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "terminal_handoff", "reason": "unrecognized_handoff_phase"},
        )

    async def _resolve_handoff_conversation(
        self, checkpoint: ExecutionRecord, handoff: RecoveryTerminalHandoff
    ) -> None:
        intent = handoff.conversation
        if intent is None:
            return
        terminal = await self._port.load_execution(checkpoint.execution_id, tenant_id=self._port._tenant_id)
        if terminal is not None and terminal.status in {
            ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
        }:
            result = await self._port._execution.executions.get_result(
                checkpoint.execution_id, tenant_id=self._port._tenant_id,
            )
            try:
                await self._port._runtime_commands.verify_conversation_turn(terminal, result)
            except AIError as error:
                if error.code is not ErrorCode.STORAGE_RECOVERY_REQUIRED:
                    raise
            else:
                # An acknowledged turn must not replay its cursor over a later turn.
                return
        session = await self._port._load_session(
            intent.session_id, tenant_id=self._port._tenant_id
        )
        if session is None:
            if self._port._conversation_durable:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_handoff", "reason": "durable_session_missing"},
                )
            _logger.info(
                "recovery conversation resolve skipped: session lost execution=%s",
                checkpoint.execution_id,
            )
            return
        conversation_archive = self._port._run_stores[PersistenceDomain.CONVERSATION]
        if conversation_archive is not self._port._run_store:
            if handoff.source_agent_run_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_handoff", "reason": "source_agent_run_missing"},
                )
            # PREPARED already references the published Conversation projection,
            # including any compaction summary. Native CP owns a different context.
            target_checkpoint = await conversation_archive.latest_checkpoint(
                agent_run_id=handoff.source_agent_run_id,
            )
            if target_checkpoint is None or target_checkpoint.state != "complete":
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_handoff", "reason": "target_complete_checkpoint_missing"},
                )
        history_id = session.history_id or intent.next_cursor.history_id
        if history_id is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "conversation_handoff", "reason": "history_id_missing"},
            )
        end_message_index = await self._port._run_store.conversation_persistence.conversation_message_count(
            history_id=history_id,
            agent_run_id=intent.next_cursor.agent_run_id,
            tenant_id=self._port._tenant_id,
        )
        effective_next_cursor = replace(
            intent.next_cursor,
            history_id=history_id,
            message_count=end_message_index,
        )
        if intent.expected_cursor is None:
            start_message_index = 0
        else:
            start_message_index = intent.expected_cursor.message_count
            if start_message_index is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_handoff", "reason": "initial_message_index_missing"},
                )
        if end_message_index <= start_message_index:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "conversation_handoff", "reason": "empty_or_reversed_message_range"},
            )

        async def commit_conversation(transaction) -> None:
            current = await self._port._legacy_sessions().get_in_transaction(
                transaction,
                intent.session_id,
                tenant_id=self._port._tenant_id,
            )
            if current.continuation == effective_next_cursor:
                return
            if current.status is SessionStatus.CLOSED:
                raise AIError(ErrorCode.SESSION_CONFLICT)
            if (
                current.active_execution_id != checkpoint.execution_id
                or current.continuation != intent.expected_cursor
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_handoff", "reason": "active_owner_or_cursor_mismatch"},
                )
            await self._port._legacy_sessions().advance_continuation_in_transaction(
                transaction,
                intent.session_id,
                tenant_id=self._port._tenant_id,
                execution_id=checkpoint.execution_id,
                expected=intent.expected_cursor,
                next_cursor=effective_next_cursor,
                release_execution=False,
                history_quality="complete",
            )


        try:
            if session.continuation != effective_next_cursor:
                await self._port._legacy_sessions().state_store.mutate(commit_conversation)
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise
            latest = await self._port._load_session(
                intent.session_id,
                tenant_id=self._port._tenant_id,
            )
            if latest is None or latest.continuation != effective_next_cursor:
                raise

        terminal = await self._port.load_execution(checkpoint.execution_id, tenant_id=self._port._tenant_id)
        if terminal is not None and terminal.status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
            result = await self._port._execution.executions.get_result(checkpoint.execution_id, tenant_id=self._port._tenant_id)
            await self._port._runtime_commands.finish_conversation_turn(
                terminal, result, message_range=(start_message_index, end_message_index),
            )

    async def complete(self, checkpoint: ExecutionRecord) -> ExecutionRecord:
        if checkpoint.recovery is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff", "reason": "recovery_checkpoint_missing"},
            )
        if checkpoint.recovery.handoff_phase is RecoveryHandoffPhase.COMPLETED:
            return checkpoint
        if checkpoint.recovery.handoff_phase is not RecoveryHandoffPhase.PREPARED:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff", "reason": "handoff_not_prepared"},
            )
        completed = replace(
            checkpoint,
            recovery=replace(checkpoint.recovery, handoff_phase=RecoveryHandoffPhase.COMPLETED, pending_tools=None),
            revision=checkpoint.revision + 1,
            updated_at=datetime.now(timezone.utc),
        )
        try:
            return await self._port._execution.executions.compare_and_swap(
                checkpoint.execution_id,
                tenant_id=self._port._tenant_id,
                expected_revision=checkpoint.revision,
                next_record=completed,
            )
        except AIError as error:
            if error.code not in {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}:
                raise
            current = await self._port._execution.executions.get_recovery(
                checkpoint.execution_id,
                tenant_id=self._port._tenant_id,
            )
            if (
                current is None
                or current.revision < completed.revision
                or replace(
                    current,
                    revision=completed.revision,
                    updated_at=completed.updated_at,
                    dependency_hold_ids=completed.dependency_hold_ids,
                ) != completed
            ):
                raise
            return current

    async def _claim_session_or_recovery_finalizing(
        self,
        execution: ExecutionRecord,
    ) -> ExecutionRecord:
        if execution.session_id is None:
            return execution
        if execution.status is not ExecutionStatus.STARTED:
            if execution.status in {
                ExecutionStatus.FINALIZING,
                ExecutionStatus.CANCELLING,
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                return execution
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        finalizing = replace(
            execution,
            status=ExecutionStatus.FINALIZING,
            revision=execution.revision + 1,
            updated_at=datetime.now(timezone.utc),
        )
        try:
            updated = await self._port._execution.executions.compare_and_swap(
                execution.execution_id,
                tenant_id=self._port._tenant_id,
                expected_revision=execution.revision,
                next_record=finalizing,
            )
            _logger.debug(
                "session execution finalization claimed: execution=%s",
                execution.execution_id,
            )
            return updated
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_CONFLICT:
                raise
            current = await self._port.load_execution(
                execution.execution_id,
                tenant_id=self._port._tenant_id,
            )
            if current is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_claim", "reason": "execution_readback_missing"},
                )
            if current.status in {
                ExecutionStatus.FINALIZING,
                ExecutionStatus.CANCELLING,
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                return current
            raise

    async def _rewrite_prepared_success_handoff(
        self,
        checkpoint: ExecutionRecord,
        *,
        target_status: ExecutionStatus,
        error_code: str,
        stop_reason: StopReason,
        error_diagnostics: ErrorDiagnostics | None = None,
    ) -> ExecutionRecord:
        handoff = checkpoint.recovery.terminal_handoff
        if (
            checkpoint.recovery.handoff_phase is not RecoveryHandoffPhase.PREPARED
            or handoff is None
            or handoff.outcome.terminal_status is not ExecutionStatus.SUCCEEDED
            or target_status
            not in {
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff_rewrite", "reason": "handoff_or_target_status_invalid"},
            )
        if (
            target_status is not ExecutionStatus.FAILED
            and error_diagnostics is not None
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_handoff_rewrite", "reason": "diagnostics_supplied_for_nonfailure"},
            )
        outcome = handoff.outcome
        terminal_payload = _terminal_error_payload(
            error_code,
            {},
            error_diagnostics,
        )
        rewritten = RecoveryTerminalHandoff(
            RecoveryTerminalOutcome(
                terminal_status=target_status,
                error_code=error_code,
                safe_error_details={},
                stop_reason=stop_reason,
                output=None,
                object_source_domain=None,
                usage=outcome.usage,
                terminal_event_type=(
                    ExecutionEventType.EXECUTION_CANCELLED
                    if target_status is ExecutionStatus.CANCELLED
                    else ExecutionEventType.EXECUTION_FAILED
                ),
                terminal_event_payload=terminal_payload,
                result_created_at=outcome.result_created_at,
                error_diagnostics=error_diagnostics,
            ),
            None,
            None,
        )
        updated = replace(checkpoint, recovery=replace(checkpoint.recovery, terminal_handoff=rewritten) , revision=checkpoint.revision + 1, updated_at=datetime.now(timezone.utc))
        try:
            result = await self._port._execution.executions.compare_and_swap(
                checkpoint.execution_id,
                tenant_id=self._port._tenant_id,
                expected_revision=checkpoint.revision,
                next_record=updated,
            )
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_CONFLICT:
                raise
            current = await self._port._execution.executions.get_recovery(
                checkpoint.execution_id,
                tenant_id=self._port._tenant_id,
            )
            if current is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_handoff_rewrite", "reason": "recovery_readback_missing"},
                )
            if current.recovery.handoff_phase is not RecoveryHandoffPhase.PREPARED:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            return current
        _logger.warning(
            "recovery success handoff rewritten: execution=%s status=%s",
            checkpoint.execution_id,
            target_status.value,
        )
        return result

    async def _commit_reconciled_terminal(
        self,
        checkpoint: ExecutionRecord,
        *,
        finish: Callable[[ExecutionRecord], Awaitable[ExecutionRecord]],
    ) -> ExecutionRecord:
        handoff = checkpoint.recovery.terminal_handoff
        if handoff is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "execution_terminal_recovery", "reason": "terminal_handoff_missing"},
            )
        outcome = handoff.outcome
        current = await self._port.load_execution(
            checkpoint.execution_id,
            tenant_id=self._port._tenant_id,
        )
        if current is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_reconciliation", "reason": "execution_missing"},
            )
        if current.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            if current.status is not outcome.terminal_status:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_reconciliation", "reason": "terminal_status_mismatch"},
                )
            return await finish(current)
        execution_ref = None
        if outcome.terminal_status is ExecutionStatus.SUCCEEDED:
            if outcome.output is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_reconciliation", "reason": "successful_output_missing"},
                )
            execution_ref = outcome.output
            if (
                outcome.output.kind == "object"
                and outcome.object_source_domain is PersistenceDomain.CHECKPOINT
            ):
                reference = outcome.output.ref
                if reference is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_reconciliation", "reason": "checkpoint_output_reference_missing"},
                    )
                payload = await read_runtime_object(self._port._checkpoint_objects, reference)
                execution_ref = StoredPayload.object(
                    await put_runtime_object(
                        self._port._execution_objects,
                        ObjectKeyFactory(self._port._namespace),
                        PersistenceDomain.EXECUTION,
                        self._port._tenant_id,
                        payload,
                    )
                )
            if (
                current.session_id is not None
                and current.status is not ExecutionStatus.FINALIZING
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_reconciliation", "reason": "session_execution_not_finalizing"},
                )
        elif current.status not in {
            ExecutionStatus.PENDING_START,
            ExecutionStatus.STARTED,
            ExecutionStatus.FINALIZING,
            ExecutionStatus.CANCELLING,
        }:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_reconciliation", "reason": "execution_not_eligible_for_unsuccessful_terminal"},
            )
        expected_idempotency_status = (
            IdempotencyStatus.RESERVED
            if current.status is ExecutionStatus.PENDING_START
            else IdempotencyStatus.STARTED
        )
        await self._port._ensure_recovery_idempotency(
            current,
            expected_status=expected_idempotency_status,
        )
        await self._port.verify_terminal_projection(
            current,
            outcome.terminal_status,
            handoff.source_agent_run_id
            if outcome.terminal_status is ExecutionStatus.SUCCEEDED
            else None,
        )
        terminal = _terminal_record(
            current,
            outcome.terminal_status,
            outcome.result_created_at,
            error_code=outcome.error_code,
            safe_error_details=outcome.safe_error_details,
            error_diagnostics=outcome.error_diagnostics,
        )
        result = ResultRecord(
            execution_ref,
            outcome.stop_reason,
            outcome.usage,
            outcome.result_created_at,
        )
        conversation_message_range = None
        if handoff.conversation is not None:
            intent = handoff.conversation
            retained_session = await self._port._load_session(intent.session_id, tenant_id=self._port._tenant_id)
            start = 0 if intent.expected_cursor is None else intent.expected_cursor.message_count
            history_id = intent.next_cursor.history_id
            if history_id is None and retained_session is not None:
                history_id = retained_session.history_id
            if history_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_reconciliation", "reason": "history_id_missing"},
                )
            end = await self._port._run_store.conversation_persistence.conversation_message_count(
                history_id=history_id, agent_run_id=intent.next_cursor.agent_run_id,
                tenant_id=self._port._tenant_id,
            )
            expected_continuation = replace(intent.next_cursor, history_id=history_id, message_count=end)
            if (start is None or end <= start or retained_session is None
                    or retained_session.continuation != expected_continuation):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_reconciliation", "reason": "retained_conversation_range_or_cursor_mismatch"},
                )
            conversation_message_range = (start, end)
        handoff_started = False

        async def finish_handoff(committed: ExecutionTerminalCommitResult) -> ExecutionRecord:
            nonlocal handoff_started
            handoff_started = True
            return await finish(committed.execution)

        try:
            terminal_agent_run_id = handoff.source_agent_run_id
            if terminal_agent_run_id is None and current.agent_run_seq > 0:
                terminal_agent_run_id = make_agent_run_id(
                    namespace=self._port._namespace,
                    tenant_id=self._port._tenant_id,
                    execution_id=current.execution_id,
                    agent_run_seq=current.agent_run_seq,
                )
            committed = await self._port._commit_execution_terminal_checkpoint(
                current,
                ExecutionTerminalCommit(
                    current.revision,
                    current.event_seq,
                    terminal,
                    result,
                    outcome.terminal_event_type,
                    dict(outcome.terminal_event_payload),
                ),
                agent_run_id=terminal_agent_run_id,
                conversation_message_range=conversation_message_range,
                handoff=finish_handoff,
            )
            current = committed.execution
        except AIError as error:
            if handoff_started:
                raise
            if error.code not in {
                ErrorCode.STORAGE_CONFLICT,
                ErrorCode.EXECUTION_RESULT_CONFLICT,
            }:
                raise
            latest = await self._port.load_execution(
                current.execution_id,
                tenant_id=self._port._tenant_id,
            )
            if latest is None or latest.status is not outcome.terminal_status:
                raise
            current = await finish(latest)
        _logger.info(
            "recovery execution terminal committed: execution=%s status=%s",
            current.execution_id,
            outcome.terminal_status.value,
        )
        return current

    async def _validate_committed_handoff(
        self,
        checkpoint: ExecutionRecord,
    ) -> None:
        handoff = checkpoint.recovery.terminal_handoff
        if handoff is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "execution_terminal_recovery", "reason": "terminal_handoff_missing"},
            )
        execution = await self._port.load_execution(
            checkpoint.execution_id,
            tenant_id=self._port._tenant_id,
        )
        if (
            execution is None
            or execution.status is not handoff.outcome.terminal_status
            or execution.error_code != handoff.outcome.error_code
            or dict(execution.safe_error_details)
            != dict(handoff.outcome.safe_error_details)
            or execution.error_diagnostics != handoff.outcome.error_diagnostics
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_readback", "reason": "execution_terminal_receipt_mismatch"},
            )
        repository = self._port._execution.executions
        result = await repository.state_store.read(
            lambda _transaction: repository.get_result(checkpoint.execution_id, tenant_id=self._port._tenant_id)
        )
        if result is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_readback", "reason": "result_missing"},
            )
        if (
            result.stop_reason is not handoff.outcome.stop_reason
            or result.usage != handoff.outcome.usage
            or result.created_at != handoff.outcome.result_created_at
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_readback", "reason": "result_metadata_mismatch"},
            )
        if handoff.outcome.terminal_status is ExecutionStatus.SUCCEEDED:
            if (
                result.output is None
                or handoff.outcome.output is None
                or result.output.digest != handoff.outcome.output.digest
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "terminal_readback", "reason": "output_digest_mismatch_or_missing"},
                )
        elif result.output is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_readback", "reason": "unsuccessful_result_has_output"},
            )
        records = await self._port._execution.idempotency.list_by_resource(
            ResourceKind.EXECUTION,
            checkpoint.execution_id,
            tenant_id=self._port._tenant_id,
        )
        if len(records) != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_readback", "reason": "expected_one_idempotency_record"},
            )
        expected_status = (
            IdempotencyStatus.COMPLETED
            if handoff.outcome.terminal_status is ExecutionStatus.SUCCEEDED
            else IdempotencyStatus.CANCELLED
            if handoff.outcome.terminal_status is ExecutionStatus.CANCELLED
            else IdempotencyStatus.FAILED
        )
        if (
            records[0].status is not expected_status
            or records[0].error_code != handoff.outcome.error_code
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_readback", "reason": "idempotency_terminal_receipt_mismatch"},
            )


def _terminal_record(
    record: ExecutionRecord,
    status: ExecutionStatus,
    now: datetime,
    *,
    error_code: str | None,
    safe_error_details: Mapping[str, JsonValue] | None = None,
    error_diagnostics: ErrorDiagnostics | None = None,
) -> ExecutionRecord:
    if status is not ExecutionStatus.FAILED and error_diagnostics is not None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "terminal_record", "reason": "diagnostics_supplied_for_nonfailure"},
        )
    return replace(
        record,
        status=status,
        revision=record.revision + 1,
        event_seq=record.event_seq + 1,
        error_code=error_code,
        safe_error_details={} if safe_error_details is None else safe_error_details,
        error_diagnostics=error_diagnostics,
        updated_at=now,
    )

def _terminal_error_payload(
    error_code: str | None,
    safe_error_details: Mapping[str, JsonValue],
    error_diagnostics: ErrorDiagnostics | None,
) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {
        "error_code": error_code,
        "safe_error_details": dict(safe_error_details),
    }
    if error_diagnostics is not None:
        payload["error_diagnostics"] = error_diagnostics.to_payload()
    return payload

def _execution_error_code(error: Exception) -> ErrorCode:
    if isinstance(error, ValidationError):
        return ErrorCode.OUTPUT_VALIDATION_FAILED
    if isinstance(error, AIError):
        return error.code
    return ErrorCode.INTERNAL_ERROR

def _execution_error_details(error: Exception) -> dict[str, JsonValue]:
    return dict(error.safe_details) if isinstance(error, AIError) else {}

def _execution_error_diagnostics(error: Exception) -> ErrorDiagnostics:
    if isinstance(error, AIError) and error.diagnostics is not None:
        return error.diagnostics
    return ErrorDiagnostics.from_exception(error)

def _secondary_execution_error(error: Exception, primary: Exception) -> AIError:
    primary_details: dict[str, JsonValue] = {
        "primary_error_code": _execution_error_code(primary).value,
        "primary_safe_error_details": _execution_error_details(primary),
    }
    if isinstance(error, AIError):
        details = dict(error.safe_details)
        details.update(primary_details)
        return AIError(
            error.code,
            category=error.category,
            retryable=error.retryable,
            operation_id=error.operation_id,
            safe_details=details,
            diagnostics=error.diagnostics,
        )
    return AIError(
        ErrorCode.INTERNAL_ERROR,
        safe_details={
            "phase": "execution_terminal_commit",
            **primary_details,
        },
        diagnostics=ErrorDiagnostics.from_exception(error),
    )


__all__ = ["_TerminalHandoffCoordinator"]
