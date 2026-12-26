#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime terminal checkpoint publication."""

import asyncio
from ._terminal_handoff import (
    _terminal_error_payload,
    _terminal_record,
)
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from linktools.core import environ
from ..agent import AgentBinding
from ..core import (
    ExecutionEventType,
    ExecutionStatus,
    IdempotencyStatus,
    JsonValue,
    StopReason,
    UsageMetrics,
    agent_run_id as make_agent_run_id,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..storage import StoredPayload
from ._execution import _TerminalMetricDelivery
from ..observe.service import (
    capture_execution_terminal,
    record_metric_observation,
    release_metric_execution_context,
)
from ..persistence import PersistenceDomain
from ..persistence.commands import TerminalConversationWrite, TerminalTraceWrite
from ..persistence.contracts import (
    ExecutionTerminalPublication,
    ExecutionEventAppend,
    RecoveryHandoffPhase,
)
from ..session import ConversationCursor, SessionTurnNotice
from ..execution import (
    ExecutionRecord,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    ResultRecord,
)
from ..persistence.runs import AgentRunCheckpoint, AgentRunRecord, StepEvent
from ..persistence.runs import ExecutionTerminalSealPlan, StateStepArchive

if TYPE_CHECKING:
    from ._local import LocalExecutionBackend

_logger = environ.get_logger("ai.runtime.local")


class _TerminalCheckpointPublisher:
    """Publish and reconcile terminal execution/checkpoint facts under existing producer ownership."""

    def __init__(self, backend: "LocalExecutionBackend") -> None:
        self._backend = backend

    async def record_committed(
        self,
        committed: ExecutionTerminalCommitResult,
        *,
        session_id: str | None,
        capture_metric: Callable[[_TerminalMetricDelivery], None] | None = None,
    ) -> None:
        if self._backend._terminal_publication is not None:
            self._backend._terminal_publication(committed if isinstance(committed, ExecutionTerminalPublication) else committed.execution)
        if session_id is not None and self._backend.turn_lifecycle.observers and isinstance(committed, ExecutionTerminalPublication) and committed.session_released:
            owner = self._backend.turn_lifecycle.owners.get(committed.execution.execution_id)
            if owner is not None and (owner.notice_admitted or owner.notice_recovery_terminal):
                owner.notice_admitted = owner.notice_recovery_terminal = False
                self._backend.turn_lifecycle.notify_turn(SessionTurnNotice(
                    "terminal", session_id, committed.execution.execution_id,
                ))
        recorder = self._backend._metric_recorder
        if recorder is None:
            return
        observation = capture_execution_terminal(
            recorder,
            source_namespace=self._backend._namespace,
            tenant_id=self._backend._tenant_id,
            result=committed,
            session_id=session_id,
        )
        release_metric_execution_context(
            recorder,
            committed.execution.execution_id,
        )

        async def deliver() -> None:
            await record_metric_observation(recorder, observation)

        if capture_metric is not None:
            capture_metric(deliver)
        else:
            await record_metric_observation(
                recorder, observation,
                defer=committed.execution.status is ExecutionStatus.CANCELLED,
            )

    def same_storage_group(
        self,
        execution: ExecutionRecord,
        *,
        status: ExecutionStatus,
        agent_run_id: str | None,
    ) -> bool:
        stores = [
            self._backend._execution.executions.state_store,
            self._backend._execution.executions.state_store,
        ]
        if execution.session_id is not None:
            stores.append(self._backend._legacy_sessions().state_store)
        if agent_run_id is not None:
            if execution.durable_trace:
                archive = self._backend._run_stores[PersistenceDomain.TRACE]
                if isinstance(archive, StateStepArchive):
                    stores.append(archive.state_store)
            if (execution.conversation and status is ExecutionStatus.SUCCEEDED
                    and (execution.session_id is not None or not execution.restart_checkpoints and not execution.durable_trace)):
                archive = self._backend._run_stores[PersistenceDomain.CONVERSATION]
                if not isinstance(archive, StateStepArchive):
                    return False
                stores.append(archive.state_store)
        return all(
            store.storage_group is stores[0].storage_group for store in stores[1:]
        )

    async def commit_same_group_recovery(
        self,
        current: ExecutionRecord,
        checkpoint: ExecutionRecord,
        *,
        status: ExecutionStatus,
        output: StoredPayload | None,
        error_code: str | None,
        stop_reason: StopReason,
        binding: AgentBinding | None,
        agent_run_id: str | None,
        usage: UsageMetrics,
        safe_error_details: Mapping[str, JsonValue] | None,
        error_diagnostics: ErrorDiagnostics | None,
        producer_generation: int | None = None,
    ) -> ExecutionRecord:
        if current.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            return current
        await self._backend.verify_terminal_projection(
            current,
            status,
            agent_run_id if status is ExecutionStatus.SUCCEEDED else None,
        )
        now = datetime.now(timezone.utc)
        if status is ExecutionStatus.SUCCEEDED:
            if binding is None or output is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "grouped_terminal_commit", "reason": "successful_output_or_binding_missing"},
                )
        elif output is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "grouped_terminal_commit", "reason": "unsuccessful_execution_has_output"},
            )
        terminal = _terminal_record(
            current,
            status,
            now,
            error_code=error_code,
            safe_error_details=safe_error_details,
            error_diagnostics=error_diagnostics,
        )
        commit = ExecutionTerminalCommit(
            current.revision,
            current.event_seq,
            terminal,
            ResultRecord(
                output if status is ExecutionStatus.SUCCEEDED else None,
                stop_reason,
                usage,
                now,
            ),
            ExecutionEventType.EXECUTION_SUCCEEDED
            if status is ExecutionStatus.SUCCEEDED
            else ExecutionEventType.EXECUTION_CANCELLED
            if status is ExecutionStatus.CANCELLED
            else ExecutionEventType.EXECUTION_FAILED,
            {"agent_run_id": agent_run_id}
            if status is ExecutionStatus.SUCCEEDED and agent_run_id is not None
            else _terminal_error_payload(
                error_code,
                safe_error_details or {},
                error_diagnostics,
            ),
        )
        commit = replace(commit, producer_generation=producer_generation)
        commit = replace(commit, execution=replace(commit.execution, recovery=replace(
            current.recovery, handoff_phase=RecoveryHandoffPhase.COMPLETED,
            terminal_handoff=None, pending_tools=None,
        )))
        conversation_agent_run = None
        conversation_checkpoint = None
        expected_cursor = None
        if (current.conversation and status is ExecutionStatus.SUCCEEDED
                and (current.session_id is not None or not current.restart_checkpoints and not current.durable_trace)):
            conversation_agent_run = await self._backend._run_store.get_agent_run(agent_run_id=agent_run_id or "")
            conversation_checkpoint = await self._backend._run_store.conversation_checkpoint(
                agent_run_id=agent_run_id or ""
            )
            expected_cursor = (await self._backend._expected_session_cursor(current) if current.session_id is not None else None)
            if conversation_agent_run is None or conversation_checkpoint is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "grouped_terminal_commit", "reason": "conversation_run_or_checkpoint_missing"},
                )
        async def publish_terminal(committed: ExecutionTerminalCommitResult) -> None:
            self._backend.publication.publish_terminal(
                current.execution_id,
                event_type=commit.terminal_event_type,
                payload=dict(commit.terminal_event_payload),
                durable_seq=committed.execution.event_seq,
            )

        committed = await self.commit(
            current,
            commit,
            agent_run_id=agent_run_id,
            handoff=publish_terminal,
            expected_cursor=expected_cursor,
            conversation_agent_run=conversation_agent_run,
            conversation_checkpoint=conversation_checkpoint,
        )
        _logger.info(
            "same-group terminal checkpoint committed: execution=%s status=%s",
            current.execution_id,
            status.value,
        )
        return committed.execution

    async def commit(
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
        async def commit_owned() -> ExecutionTerminalCommitResult:
            nonlocal commit, conversation_agent_run, conversation_checkpoint
            payload_ids: tuple[str, ...] = ()
            checkpoint_payload = None
            plan: ExecutionTerminalSealPlan | None = None
            durable_commit = False
            pending_count = 0
            selected_audit: tuple[ExecutionEventAppend, ...] = ()
            try:
                if current.restart_checkpoints and agent_run_id is not None:
                    await self._backend._agent_run_lifecycle.checkpoint_persistence.materialize_recovery_checkpoint(
                        agent_run_id=agent_run_id,
                        require_complete=commit.execution.status is ExecutionStatus.SUCCEEDED,
                    )
                if (self._backend._execution_buffer is not None and agent_run_id is not None
                        and commit.producer_generation is not None
                        and conversation_checkpoint is not None
                        and not self._backend._execution_buffer.rejection_settled(current.execution_id)
                        and not self._backend._agent_run_lifecycle.trace_buffer_failure_settled(
                            agent_run_id, execution_id=current.execution_id,
                            producer_generation=commit.producer_generation)):
                    checkpoint_payload = await self._backend._agent_run_lifecycle.capture_agent_run_checkpoint_payload(
                        agent_run_id, execution_id=current.execution_id,
                        producer_generation=commit.producer_generation, include_interrupted=True,
                    )
                state_archive = current.durable_trace and isinstance(
                    self._backend._run_stores[PersistenceDomain.TRACE],
                    StateStepArchive,
                )
                if state_archive:
                    if plan is None:
                        candidate_agent_run_ids = tuple(
                            make_agent_run_id(
                                namespace=self._backend._namespace,
                                tenant_id=self._backend._tenant_id,
                                execution_id=current.execution_id,
                                agent_run_seq=sequence,
                            )
                            for sequence in range(1, current.agent_run_seq + 1)
                        )
                        candidate_agent_run_ids = await self.existing_agent_run_ids(
                            candidate_agent_run_ids
                        )
                        try:
                            plan = await self._backend._agent_run_lifecycle.prepare_execution_terminal_seal(
                                execution_id=current.execution_id,
                                agent_run_ids=candidate_agent_run_ids,
                                binding_digest=current.binding_digest,
                            )
                        except Exception as error:
                            if (commit.execution.status not in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}
                                    or agent_run_id is None or commit.producer_generation is None
                                    or not await self._backend._agent_run_lifecycle.settle_trace_buffer_failure(
                                        agent_run_id, execution_id=current.execution_id,
                                        producer_generation=commit.producer_generation, error=error,
                                    )):
                                raise
                            # Only a known rejected tail can be removed from this
                            # failure/cancellation plan. Keep its control intent and
                            # accepted prefix; unknown source outcomes are not retried.
                            plan = await self._backend._agent_run_lifecycle.prepare_execution_terminal_seal(
                                execution_id=current.execution_id,
                                agent_run_ids=candidate_agent_run_ids,
                                binding_digest=current.binding_digest,
                            )
                if agent_run_id is not None and not state_archive:
                    await self._backend._agent_run_lifecycle.flush_execution_projection(
                        agent_run_id,
                        execution_id=current.execution_id,
                    )
                async with self._backend.publication.lock(current.execution_id):
                    commit, selected_checkpoint, payload_ids = await self._backend.publication.prepare_terminal_payload(
                        current, commit, checkpoint_payload=checkpoint_payload,
                    )
                    if self._backend._execution_buffer is not None:
                        if selected_checkpoint is not None:
                            if agent_run_id is None or commit.producer_generation is None:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "grouped_terminal_commit", "reason": "checkpoint_owner_or_generation_missing"},
                                )
                            selected_run, selected_record = await self._backend._agent_run_lifecycle.decode_agent_run_checkpoint_payload(
                                selected_checkpoint, agent_run_id=agent_run_id,
                                producer_generation=commit.producer_generation,
                            )
                            if conversation_checkpoint is not None:
                                conversation_agent_run = selected_run
                                conversation_checkpoint = (None if selected_record is None else replace(selected_record,
                                    messages=conversation_checkpoint.messages,
                                    context_messages=conversation_checkpoint.context_messages,
                                    idempotency_key=conversation_checkpoint.idempotency_key))
                        elif self._backend._execution_buffer.rejection_settled(current.execution_id):
                            conversation_agent_run = conversation_checkpoint = None
                        self._backend._execution_buffer.seal(current.execution_id, payload_ids)
                    selected_audit = await self._backend.publication.source_prefix(current.execution_id)
                    pending_count = len(selected_audit)
                    try:
                        committed = (
                            await self.commit_locked(
                                current,
                                commit,
                                agent_run_id=agent_run_id,
                                expected_cursor=expected_cursor,
                                conversation_agent_run=conversation_agent_run,
                                conversation_checkpoint=conversation_checkpoint,
                                conversation_message_range=conversation_message_range,
                                                    terminal_plan=plan,
                            )
                        )
                    except AIError as source_error:
                        if (self._backend._execution_buffer is not None and source_error.code in {
                                ErrorCode.STORAGE_CONFLICT, ErrorCode.EXECUTION_RESULT_CONFLICT}):
                            # A code alone is not a receipt: even post-commit
                            # local settlement may fail. Observe source first.
                            canonical = await self._backend.load_execution(current.execution_id, tenant_id=self._backend._tenant_id)
                            if canonical is None:
                                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "execution_terminal_readback"}) from source_error
                            if canonical.status in {
                                    ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
                                if canonical.status is commit.execution.status and canonical.result == commit.result:
                                    # Reuse full canonical/audit readback below;
                                    # never reopen a possibly committed batch.
                                    raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "execution_terminal_readback"}) from source_error
                                self._backend._execution_buffer.reject_source(current.execution_id, payload_ids)
                                self._backend._execution_buffer.discard(current.execution_id)
                            else:
                                self._backend._execution_buffer.reject_source(current.execution_id, payload_ids)
                        raise
                    durable_commit = True
                    if self._backend._execution_buffer is not None:
                        self._backend._execution_buffer.confirm(current.execution_id, payload_ids)
                    self._backend.publication.confirm_source(current.execution_id, pending_count)
                if self._backend._execution_buffer is not None:
                    await self._backend._execution_buffer.release(current.execution_id)
                try:
                    self._backend.publication.confirm_committed(
                        current.execution_id,
                        pending_count=pending_count,
                        durable_seq=committed.execution.event_seq,
                    )
                    if plan is not None:
                        await self._backend._agent_run_lifecycle.finalize_execution_terminal_seal(
                            plan
                        )
                except BaseException:
                    _logger.error(
                        "local terminal finalization failed after durable commit: "
                        "execution=%s",
                        current.execution_id,
                        exc_info=True,
                    )
                    if plan is not None:
                        try:
                            await asyncio.shield(
                                self._backend._agent_run_lifecycle.reconcile_execution_terminal_seal(
                                    plan
                                )
                            )
                        except BaseException:
                            _logger.error(
                                "local terminal seal reconciliation failed after "
                                "durable commit: execution=%s",
                                current.execution_id,
                                exc_info=True,
                            )
                return committed
            except BaseException as error:
                if (plan is not None or not current.durable_trace) and not durable_commit:
                    if (
                        isinstance(error, AIError)
                        and error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
                    ):
                        observed = await self._backend.load_execution(
                            current.execution_id,
                            tenant_id=self._backend._tenant_id,
                        )
                        if (
                            observed is not None
                            and observed.status
                            in {
                                ExecutionStatus.SUCCEEDED,
                                ExecutionStatus.FAILED,
                                ExecutionStatus.CANCELLED,
                            }
                        ):
                            if (
                                observed.status is not commit.execution.status
                                or observed.result != commit.result
                                or observed.error_code
                                != commit.execution.error_code
                                or observed.restart_checkpoints != current.restart_checkpoints
                                or observed.durable_trace != current.durable_trace
                                or observed.conversation != current.conversation
                            ):
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "terminal_commit_readback", "reason": "execution_terminal_state_mismatch"},
                                ) from error
                            if not current.durable_trace:
                                if (observed.history_seal_digest is not None
                                        or commit.producer_generation is not None
                                        and observed.producer_generation != commit.producer_generation):
                                    raise AIError(
                                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                                        safe_details={"phase": "terminal_commit_readback", "reason": "terminal_history_seal_or_generation_mismatch"},
                                    ) from error
                            try:
                                await self._backend._runtime_commands.verify_conversation_turn(observed, commit.result)
                            except AIError as publication_error:
                                raise error from publication_error
                            if self._backend._execution_buffer is not None:
                                expected_events = (*selected_audit, ExecutionEventAppend(
                                    commit.terminal_event_type, commit.terminal_event_payload))
                                if observed.event_seq != current.event_seq + len(expected_events):
                                    raise AIError(
                                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                                        safe_details={"phase": "terminal_commit_readback", "reason": "terminal_event_count_mismatch"},
                                    ) from error
                                offset = current.event_seq
                                remaining = expected_events
                                while remaining:
                                    page = await self._backend._execution.events.list(
                                        current.execution_id, tenant_id=self._backend._tenant_id,
                                        after_event_seq=offset, limit=min(len(remaining), 100),
                                    )
                                    if not page.items or len(page.items) > len(remaining):
                                        raise AIError(
                                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                                            safe_details={"phase": "terminal_commit_readback", "reason": "terminal_event_page_incomplete"},
                                        ) from error
                                    for actual, expected in zip(page.items, remaining, strict=False):
                                        offset += 1
                                        if (actual.event_seq != offset or actual.event_type != expected.event_type
                                                or actual.payload != expected.payload):
                                            raise AIError(
                                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                                safe_details={"phase": "terminal_commit_readback", "reason": "terminal_event_receipt_mismatch"},
                                            ) from error
                                    remaining = remaining[len(page.items):]
                            committed = ExecutionTerminalCommitResult(
                                observed,
                                commit.result,
                            )
                            durable_commit = True
                            if self._backend._execution_buffer is not None:
                                self._backend._execution_buffer.confirm(current.execution_id, payload_ids)
                                await self._backend._execution_buffer.release(current.execution_id)
                            self._backend.publication.confirm_source(current.execution_id, pending_count)
                            self._backend.publication.confirm_committed(
                                current.execution_id,
                                pending_count=pending_count,
                                durable_seq=observed.event_seq,
                            )
                            if plan is not None:
                                await asyncio.shield(
                                    self._backend._agent_run_lifecycle.reconcile_execution_terminal_seal(
                                        plan
                                    )
                                )
                            return committed
                        if plan is not None:
                            await self._backend._agent_run_lifecycle.discard_execution_terminal_seal(
                                plan
                            )
                    elif plan is not None:
                        await self._backend._agent_run_lifecycle.discard_execution_terminal_seal(
                            plan
                        )
                raise

        task = asyncio.create_task(
            commit_owned(),
            name=f"ai-terminal-boundary-{current.execution_id}",
        )
        committed, cancellation = await self._backend._await_checkpoint_task(
            task,
            label="terminal",
            execution_id=current.execution_id,
        )
        if handoff is not None:
            completed = await handoff(committed)
            if completed is not None:
                if completed != committed.execution:
                    committed = ExecutionTerminalCommitResult(completed, committed.result)
        await self.record_committed(
            committed, session_id=current.session_id,
        )
        if cancellation is not None:
            raise cancellation
        return committed

    async def existing_agent_run_ids(
        self,
        candidate_agent_run_ids: Sequence[str],
    ) -> tuple[str, ...]:
        existing: list[str] = []
        execution_archive = self._backend._run_stores[PersistenceDomain.TRACE]
        for agent_run_id in dict.fromkeys(candidate_agent_run_ids):
            staged = await self._backend._run_store.get_agent_run(agent_run_id=agent_run_id)
            if staged is not None:
                existing.append(agent_run_id)
                continue
            archived = await execution_archive.get_agent_run(agent_run_id=agent_run_id)
            if archived is not None:
                existing.append(agent_run_id)
                continue
            if isinstance(execution_archive, StateStepArchive):
                head = await execution_archive.execution_history_head(agent_run_id)
                if head != (0, 0, 0, "empty"):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_agent_run_readback", "reason": "unexpected_step_head_without_agent_runs"},
                    )
        return tuple(existing)

    async def commit_locked(
        self,
        current: ExecutionRecord,
        commit: ExecutionTerminalCommit,
        *,
        agent_run_id: str | None,
        expected_cursor: ConversationCursor | None = None,
        conversation_agent_run: AgentRunRecord | None = None,
        conversation_checkpoint: AgentRunCheckpoint | None = None,
        conversation_message_range: tuple[int, int] | None = None,
        terminal_plan: ExecutionTerminalSealPlan | None,
    ) -> ExecutionTerminalCommitResult:
        pending_audit = await self._backend.publication.source_prefix(current.execution_id)
        agent_run = None
        step_events: Sequence[StepEvent] = ()
        checkpoints: Sequence[AgentRunCheckpoint] = ()
        if terminal_plan is not None:
            execution_projections = terminal_plan.projections
            if execution_projections:
                agent_run = execution_projections[0].run
        else:
            execution_projections = ()
        next_cursor = None
        if current.conversation and agent_run_id is not None:
            history_id = None
            if current.session_id is not None:
                capture = self._backend._owned_attempt_capture(current)
                session = (capture.session if capture is not None else
                    await self._backend._load_session(current.session_id, tenant_id=self._backend._tenant_id))
                if session is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "terminal_checkpoint_commit", "reason": "conversation_session_missing"},
                    )
                history_id = session.history_id or (
                    None
                    if session.continuation is None
                    else session.continuation.history_id
                )
            next_cursor = ConversationCursor(agent_run_id, history_id=history_id)
        owner = self._backend.turn_lifecycle.owners.get(current.execution_id)
        committed = await self._backend._runtime_commands.commit_terminal_checkpoint(
            commit,
            start_identity=(None if owner is None or owner.reservation.idempotency.status is not IdempotencyStatus.STARTED
                            else owner.reservation.idempotency),
            conversation=TerminalConversationWrite(
                session_turn=None if owner is None else owner.session_turn,
                session_id=current.session_id,
                expected_cursor=expected_cursor,
                next_cursor=next_cursor,
                run=conversation_agent_run,
                checkpoint=conversation_checkpoint,
                message_range=conversation_message_range,
            ),
            expected_execution=current,
            turn_fence=self._backend._source_turn_fence(owner),
            trace=TerminalTraceWrite(
                run=agent_run,
                events=step_events,
                checkpoints=checkpoints,
                projections=execution_projections,
            ),
            capability_run_id=agent_run_id,
            audit_events=pending_audit,
            background_tasks=self._backend._execution_task_set(current.execution_id),
        )
        return committed
