#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local runtime pending execution lifecycle."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from time import monotonic_ns
from typing import TYPE_CHECKING
from ._feature_policy import _runtime_feature_policy
from ._execution_payload import _materialize_execution_payloads
from ._execution_buffer import _ExecutionPayloadCapture
from ._pending_turn import _PendingExecutionTurn
from ..core import (
    ExecutionEventType,
    ExecutionStatus,
    IdempotencyStatus,
    SessionStatus,
    ToolOperationStatus,
)
from ..errors import AIError, ErrorCode
from ..storage import TurnCoordination
from ..execution import ExecutionRequest
from ..persistence.commands import StartStateCommands
from ..persistence.contracts import ToolOperationRecord
from ..session import SessionRecord
from ..execution import (
    ExecutionRecord,
    ExecutionStartReservation,
)
from ..persistence.runs import RuntimeAgentRunStore
from ._turn_owner import _InitialAttemptCapture

if TYPE_CHECKING:
    from ._local import LocalExecutionBackend
    from ._turn_owner import _OwnedExecutionTurn
    from ..persistence.contracts import AgentAttemptClaim, LoadedModelContext, RuntimePayloadRef
    from ..persistence.runs import ContentArchive, PreparedArchive
    from ..persistence.state import Observed
    from ..execution import ExecutionInputContext


class _RuntimePendingExecution:
    """Coordinate pending execution admission, promotion and source cleanup."""

    def __init__(self, backend: "LocalExecutionBackend") -> None:
        self._backend = backend

    async def activate_prepared_attempt(
        self,
        claim: "AgentAttemptClaim",
        agent_run_id: str,
        accepted_context: "ExecutionInputContext",
        loaded_context: "LoadedModelContext",
        prepared_context: "RuntimePayloadRef",
        context_write: "tuple[ContentArchive, PreparedArchive] | None",
        *,
        owner: "_OwnedExecutionTurn | None",
    ) -> "tuple[ExecutionRecord, Observed[ExecutionRecord] | None]":
        execution_id = claim.execution_id

        async def commit_durable() -> "tuple[ExecutionRecord, Observed[ExecutionRecord]]":
            reference, write = prepared_context, context_write
            if write is None:
                prepared = await self._backend._context_archive.prepare(
                    accepted_context, history_root=loaded_context.archive_root,
                    history_digest=loaded_context.archive_digest,
                )
                reference, write = prepared.reference, (prepared.archive, prepared.records)
            activated = await self._backend._runtime_commands.start_commands.commit_prepared_agent_attempt_checkpoint(
                claim, reference, context_write=write,
                observed=None if owner is None else owner.observed,
                turn_fence=self._backend._source_turn_fence(owner),
            )
            return activated.value, activated

        pending = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
        if pending is None:
            return await commit_durable()
        async with pending.boundary:
            if self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id) is not pending:
                return await commit_durable()
            current = pending.activate(agent_run_id, prepared_context, now=datetime.now(timezone.utc))
            pending.history_root = loaded_context.archive_root
            pending.history_digest = loaded_context.archive_digest
            if self._backend._execution_buffer is not None:
                await self._backend._execution_buffer.append(_ExecutionPayloadCapture(
                    current, pending.reservation,
                    audit_events=tuple(self._backend.publication.pending_events.get(execution_id, ())),
                ))
            assert self._backend._pending_turns.coordination is not None and pending.coordination is not None
            await self._backend._pending_turns.coordination.publish(current, pending.coordination)
            return current, None

    async def pending_execution(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord | None:
        local = await self._backend._pending_turns.read_execution(execution_id, tenant_id=tenant_id)
        if local is not None:
            return local
        owner = self._backend.turn_lifecycle.owners.get(execution_id) if tenant_id == self._backend._tenant_id else None
        if owner is not None and owner.observed is not None and not owner.stopping:
            # This owner has already committed the execution identity to the
            # source; the event reader still authorizes the current source header.
            return None
        return await self._backend._pending_turns.read_remote_execution(execution_id, tenant_id=tenant_id)

    def require_pending_producer(
        self, execution_id: str, generation: int, allow_cancelling: bool,
    ) -> bool:
        owner = self._backend.turn_lifecycle.owners.get(execution_id)
        if owner is not None and not allow_cancelling:
            self._backend.turn_lifecycle.require_dispatch(owner)
        turn = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
        if turn is None or turn.committed is not None:
            return False
        turn.require_active(generation, allow_cancelling=allow_cancelling)
        owner = self._backend.turn_lifecycle.owners.get(execution_id)
        if owner is None or owner.scope is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        owner.scope.require_active()
        if owner.cancel_requested and not allow_cancelling:
            raise AIError(ErrorCode.EXECUTION_CANCELLED)
        return True

    async def start_pending(
        self, request: ExecutionRequest, reservation: ExecutionStartReservation,
        session: SessionRecord | None, coordination: TurnCoordination | None,
    ) -> str | None:
        execution = reservation.execution
        binding = await self._backend._execution_binding(execution, request.resolved_binding)
        policy = _runtime_feature_policy(binding.compiled_agent.runtime_contributions)
        if (self._backend._commit.mode != "terminal" or execution.restart_checkpoints
                or coordination is None or self._backend._pending_turns.coordination is None
                or not self._backend._pending_turns.coordination.supports_pending_views
                or not execution.conversation or not await self._backend._can_prepare_initial_attempt(execution, binding)
                or execution.budget_scope_id is not None or execution.memory_scope is not None
                or not self._backend._conversation_durable or not self._backend._execution_objects_durable
                or not isinstance(self._backend._run_store, RuntimeAgentRunStore)):
            return None
        # Trace cannot publish against a pending owner that has no source row.
        # Until promotion, the pending terminal commit owns the entire Trace prefix.
        if execution.durable_trace:
            trace_commit = policy.trace_commit
            if (trace_commit is None or trace_commit.mode != "terminal"
                    or self._backend._execution_buffer is None and trace_commit.buffer is None):
                return None
        if (execution.planning or execution.fork_base_execution_id is not None
                or execution.previous_execution_id is not None):
            return None
        owner = self._backend.turn_lifecycle.owners.get(execution.execution_id)
        if owner is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        self._backend.turn_lifecycle.require_dispatch(owner)
        await self._backend._validate_start(request, execution)
        if not self._backend._accepting:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if coordination.lease is None or coordination.execution_id != execution.execution_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        coordinator = self._backend._pending_turns.coordination
        identity = reservation.idempotency
        turn = None
        try:
            # The previous owner may have committed and released after the
            # service's idempotency read. Confirm the source after winning a new
            # ephemeral claim, before starting any model work.
            repository = self._backend._execution.idempotency
            existing, current_session = await StartStateCommands.read_pending_admission(
                repository, identity.scope, identity.idempotency_key, tenant_id=self._backend._tenant_id,
                sessions=self._backend._conversation.sessions if session is not None else None,
                session_id=session.session_id if session is not None else None,
            )
            if existing is not None:
                if existing.request_digest != identity.request_digest:
                    raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                if existing.status is IdempotencyStatus.START_UNKNOWN:
                    raise AIError(
                        ErrorCode.EXECUTION_START_UNKNOWN,
                        safe_details={"phase": "execution_admission", "reason": "idempotency_start_unconfirmed"},
                    )
                # Let the canonical reservation owner apply terminal replay semantics.
                return None
            if session is not None:
                if current_session is None:
                    raise AIError(ErrorCode.STORAGE_NOT_FOUND)
                if current_session.owner_principal_id != session.owner_principal_id:
                    raise AIError(ErrorCode.AUTHORIZATION_DENIED)
                if current_session.agent_id != session.agent_id:
                    raise AIError(ErrorCode.SESSION_BINDING_MISMATCH)
                if current_session.cwd != session.cwd:
                    raise AIError(ErrorCode.SESSION_CONFLICT)
                if current_session.status is not SessionStatus.OPEN:
                    raise AIError(ErrorCode.SESSION_CONFLICT)
                if (current_session.active_execution_id is not None
                        or current_session.continuation != session.continuation):
                    raise AIError(ErrorCode.SESSION_BUSY)
                session = current_session
            turn, created = self._backend._pending_turns.admit(
                self._backend._tenant_id, reservation, session, now=datetime.now(timezone.utc),
            )
            if not created:
                return turn.execution.execution_id
            turn.coordination = coordination
            turn.promote_tools = lambda: self.promote_pending_execution(execution.execution_id, allow_cancelled=True)
            turn.promotion_claim_id = coordination.owner_id
            if self._backend._execution_buffer is not None:
                await self._backend._execution_buffer.append(_ExecutionPayloadCapture(turn.execution, turn.reservation))
            await coordinator.publish(turn.execution, coordination)
            if not self._backend._accepting:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            self._backend._live_broker.prepare_local_producer(execution.execution_id)
            self._backend._live_broker.register_local_producer(execution.execution_id, 0)
            self._backend._live_broker.publish_event(
                execution.execution_id, ExecutionEventType.EXECUTION_STARTED, {}, durable_seq=None,
            )
            self._backend.turn_lifecycle.require_dispatch(owner)
            self._backend._terminal_events[execution.execution_id] = asyncio.Event()
            task = asyncio.create_task(
                self._backend._run(request, turn.execution, initial_attempt=_InitialAttemptCapture(
                    turn.execution, turn.session,
                )), name=f"ai-execution-{execution.execution_id}",
            )
            self._backend._tasks[execution.execution_id] = task
            task.add_done_callback(
                lambda completed: self._backend._task_done(execution.execution_id, completed)
            )
            return turn.execution.execution_id
        except BaseException:
            if turn is not None:
                if owner.stopping:
                    failure = self._backend.worker_failure(execution.execution_id, tenant_id=self._backend._tenant_id)
                    if failure is None:
                        failure = AIError(ErrorCode.STORAGE_CONFLICT,
                                          safe_details={"phase": "turn_owner_lost"})
                        self._backend._record_worker_failure(execution.execution_id, failure)
                    self._backend._pending_turns.fail(turn, failure)
                    # Reuse the unsubmitted/unknown checks after this exact
                    # owner has settled and released. Waiting here would cycle
                    # with owner.closed; the global close drain owns cleanup.
                    cleanup = asyncio.create_task(self.cleanup_failed_pending_turn(turn, forget=True))
                    self._backend._track_checkpoint_task(cleanup, "pending_admission_release")
                else:
                    self._backend._pending_turns.release(turn)
                    if self._backend._execution_buffer is not None:
                        self._backend._execution_buffer.discard(execution.execution_id)
                        await self._backend._execution_buffer.release(execution.execution_id)
                        self._backend._execution_buffer.release_owner(execution.execution_id)
            # Until this method returns an ID, the admission owner retains the
            # lease and releases it on failure.
            raise

    async def check_pending_lease(self, turn: _PendingExecutionTurn, *, allow_cancelled: bool) -> None:
        owner = self._backend.turn_lifecycle.owners.get(turn.execution.execution_id)
        if owner is None or owner.scope is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        owner.scope.require_active()
        if not allow_cancelled and (owner.cancel_requested
                                    or turn.execution.status is ExecutionStatus.CANCELLING):
            raise asyncio.CancelledError

    async def promote_pending_execution(self, execution_id: str, *, allow_cancelled: bool = False) -> None:
        """Establish source authority before effects or dependent work can begin."""
        turn = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
        if turn is None:
            await self.promote_remote_pending(execution_id)
            return
        await self._backend._pending_turns.settle(turn)
        async with turn.boundary:
            if self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id) is not turn:
                return
            if turn.committing or turn.uncertain:
                raise AIError(
                    ErrorCode.STORAGE_COMMIT_UNKNOWN,
                    safe_details={"phase": "pending_turn_promotion", "reason": "pending_turn_commit_unconfirmed"},
                )
            if turn.failure is not None:
                raise turn.failure

            await self.check_pending_lease(turn, allow_cancelled=allow_cancelled)
            reservation = turn.reservation
            context = turn.execution.input_context
            if self._backend._execution_buffer is not None:
                captured, _ids = await self._backend._execution_buffer.read(execution_id)
                if captured.reservation is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "pending_execution_promotion", "reason": "reservation_missing"},
                    )
                reservation = captured.reservation
                context = captured.execution.input_context
            reservation = replace(reservation, execution=await _materialize_execution_payloads(
                reservation.execution, input_materializer=self._backend._input_materializer,
                tenant_id=self._backend._tenant_id,
            ))
            context_write = None
            if context is not None:
                prepared = await self._backend._context_archive.prepare(await self._backend.load_input_context(context),
                    history_root=turn.history_root, history_digest=turn.history_digest)
                context = prepared.reference
                context_write = (prepared.archive, prepared.records)
            if turn.coordination is None or turn.coordination.execution_id != execution_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            claim = turn.promotion_claim_id or turn.coordination.owner_id
            if (claim != turn.coordination.owner_id
                    or (turn.execution.agent_run_seq > 0 and turn.execution.producer_claim_id != claim)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            turn.promotion_claim_id = claim
            tool_operations = tuple(turn.tool_operations.values())
            confirmed: ExecutionRecord | None = None

            async def accept(execution: ExecutionRecord) -> None:
                nonlocal confirmed
                # Keep the original promotion receipt even if a later outcome
                # write is unknown. Its submitted tuple must not be replaced by
                # the working set, nor checked again after those writes settle.
                confirmed = execution
                await self.settle_promoted_tools(turn, tool_operations)
                turn.uncertain = False
                turn.failure = None
                self._backend._worker_failures.pop(execution_id, None)
                turn.promoted = True
                self._backend._pending_turns.release(turn)
                self._backend._live_broker.confirm_events(execution_id, first_event_seq=1, count=1)

            async def confirm() -> None:
                value = confirmed
                if value is None:
                    value = await self._backend._runtime_commands.pending_commands.read_pending_turn_promotion(
                        reservation, expected_session=turn.session,
                        captured_input_context=context, producer_claim_id=claim, tool_operations=tool_operations,
                    )
                if value is None:
                    # Absence does not prove rollback of the original unknown attempt.
                    raise turn.failure or AIError(
                        ErrorCode.STORAGE_COMMIT_UNKNOWN,
                        safe_details={"phase": "pending_turn_promotion", "reason": "promotion_receipt_not_observed"},
                    )
                execution = value
                checkpoint = execution
                failure = turn.failure
                await accept(execution)
                if failure is not None and not self._backend.worker_installed(execution_id):
                    # Its known effects are settled before the stopped worker's
                    # failure. Confirmation never permits a model replay.
                    terminal = await self._backend.terminal_outcomes.commit_failure(
                        execution, failure, agent_run_id=checkpoint.recovery.agent_run_id,
                        producer_generation=None if context is None else 2,
                    )
                    if context is not None:
                        await self._backend._discard_terminal_producer_tail(
                            terminal, agent_run_id=checkpoint.recovery.agent_run_id, producer_generation=2,
                        )

            async def promote_owned() -> None:
                execution = await self._backend._runtime_commands.pending_commands.promote_pending_turn(
                    reservation, expected_session=turn.session,
                    captured_input_context=context, producer_claim_id=claim, context_write=context_write,
                    tool_operations=tool_operations,
                    authority=self._backend._pending_turns.coordination.execution_authority(turn.coordination),
                )
                await accept(execution)

            await self.check_pending_lease(turn, allow_cancelled=allow_cancelled)
            turn.reconcile = lambda: self.reconcile_pending_boundary(turn, confirm)
            task = asyncio.create_task(promote_owned(), name=f"ai-promote-pending-{execution_id}")
            try:
                _result, cancellation = await self._backend._await_checkpoint_task(
                    task, label="pending promotion", execution_id=execution_id,
                )
            except AIError as error:
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    turn.uncertain = True
                raise
            if cancellation is not None:
                raise cancellation

    async def settle_promoted_tools(
        self, turn: _PendingExecutionTurn, submitted: Sequence[ToolOperationRecord],
    ) -> None:
        """Transfer late outcomes only after the original admission is confirmed."""
        if len(submitted) != len(turn.tool_operations):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "pending_tool_settlement", "reason": "submitted_tool_operation_count_mismatch"},
            )
        for original in submitted:
            current = turn.tool_operations.get(original.tool_operation_id)
            if current == original:
                continue
            if (current is None or original.owner is None
                    or current.fence != original.fence
                    or current.owner != (None if current.status is ToolOperationStatus.PENDING else original.owner)):
                raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)
            if current.status in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}:
                await self._backend._runtime_commands.tool_commands.commit_tool_terminal(
                    current.tool_operation_id, tenant_id=self._backend._tenant_id,
                    owner=original.owner, fence=original.fence,
                    result_payload=current.result_payload, error_code=current.error_code,
                    error_payload=current.error_payload,
                )
            elif current.status is ToolOperationStatus.PENDING:
                await self._backend._runtime_commands.tool_commands.commit_tool_deferred(
                    current.tool_operation_id, tenant_id=self._backend._tenant_id,
                    owner=original.owner, fence=original.fence,
                )
            elif current.status is ToolOperationStatus.EFFECT_UNKNOWN:
                if self._backend._tool_operations is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                await self._backend._tool_operations.mark_effect_unknown(
                    current.tool_operation_id, tenant_id=self._backend._tenant_id,
                    owner=original.owner, fence=original.fence, error_code=current.error_code,
                )
            else:
                raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)

    async def promote_remote_pending(self, execution_id: str) -> None:
        coordinator = self._backend._pending_turns.coordination
        if coordinator is None:
            return
        if await self._backend.load_execution(execution_id, tenant_id=self._backend._tenant_id) is not None:
            return
        owner_id = await coordinator.request_promotion(execution_id, tenant_id=self._backend._tenant_id)
        if owner_id is None:
            if await self._backend.load_execution(execution_id, tenant_id=self._backend._tenant_id) is not None:
                return
            raise AIError(ErrorCode.EXECUTION_NOT_READY)
        pause = 0.05
        deadline_ns = monotonic_ns() + 30_000_000_000
        while True:
            # Only an authoritative source row permits the original dependency
            # operation. The cache hint is neither an ACK nor an admission.
            if await self._backend.load_execution(execution_id, tenant_id=self._backend._tenant_id) is not None:
                return
            if monotonic_ns() >= deadline_ns:
                raise AIError(ErrorCode.EXECUTION_NOT_READY, safe_details={"phase": "pending_promotion_timeout"})
            if not await coordinator.remote_promotion_pending(
                execution_id, owner_id, tenant_id=self._backend._tenant_id,
            ):
                if await self._backend.load_execution(execution_id, tenant_id=self._backend._tenant_id) is not None:
                    return
                raise AIError(ErrorCode.EXECUTION_NOT_READY)
            await asyncio.sleep(pause)
            pause = min(1.0, pause * 2)

    async def cleanup_failed_pending_turn(
        self, turn: _PendingExecutionTurn, *, forget: bool = False,
    ) -> None:
        """Drop only a stopped turn which never submitted a source boundary."""
        execution_id = turn.execution.execution_id

        def failed_turn() -> bool:
            return (self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id) is turn
                    and turn.failure is not None and not turn.uncertain
                    and execution_id in self._backend._worker_failures and not self._backend.worker_installed(execution_id))

        def eligible() -> bool:
            return (failed_turn() and not turn.committing
                    and turn.committed is None and turn.reconcile is None)

        def quiescent() -> bool:
            recovery = self._backend._recovery_reconcile_tasks.get(execution_id)
            monitor = self._backend.turn_lifecycle.monitors.get(execution_id)
            return (eligible() and (recovery is None or recovery.done())
                    and (monitor is None or monitor.done())
                    and not any(task is not asyncio.current_task() and not task.done()
                                for task in self._backend._execution_task_map().get(execution_id, ())))

        if not failed_turn():
            return
        owner = self._backend.turn_lifecycle.owners.get(execution_id)
        if owner is not None and owner.lifetime is not asyncio.current_task():
            await owner.closed.wait()
        else:
            monitor = self._backend.turn_lifecycle.monitors.get(execution_id)
            if monitor is not None and monitor is not asyncio.current_task():
                monitor.cancel()
                await asyncio.gather(asyncio.shield(monitor), return_exceptions=True)
                if self._backend.turn_lifecycle.monitors.get(execution_id) is monitor:
                    self._backend.turn_lifecycle.monitors.pop(execution_id)
        if not failed_turn():
            return
        if not eligible() or not isinstance(self._backend._run_store, RuntimeAgentRunStore):
            return
        while True:
            pending = tuple(task for task in self._backend._execution_task_map().get(execution_id, ())
                            if task is not asyncio.current_task() and not task.done())
            if not pending:
                break
            await asyncio.gather(*(asyncio.shield(task) for task in pending), return_exceptions=True)
        async with turn.boundary:
            if not quiescent():
                return
            coordinator = self._backend._pending_turns.coordination
            if coordinator is None or turn.coordination is None:
                raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, safe_details={
                    "phase": "execution_runtime", "reason": "pending_turn_coordination_unavailable",
                })
            if await coordinator.read_owner(execution_id, tenant_id=self._backend._tenant_id) is not None:
                raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED,
                              safe_details={"phase": "pending_cleanup_owner"})
            if not quiescent():
                return
            if self._backend._execution_buffer is not None:
                self._backend._execution_buffer.require_unsubmitted(execution_id)
            await self._backend._run_store.discard_unsubmitted_execution_staging(execution_id)
            if self._backend._execution_buffer is not None:
                self._backend._execution_buffer.discard(execution_id)
                await self._backend._execution_buffer.flush_cleanup(execution_id)
            async with self._backend.publication.lock(execution_id):
                self._backend.publication.pending_events.pop(execution_id, None)
            # Live observers still receive the original failure, not a missing
            # execution or a fabricated terminal result. Close alone forgets it.
            if forget:
                self._backend._pending_turns.release(turn)
                self._backend._worker_failures.pop(execution_id, None)

    async def reconcile_pending_boundary(
        self, turn: _PendingExecutionTurn, confirm: Callable[[], Awaitable[None]],
    ) -> None:
        async with turn.boundary:
            if not turn.uncertain:
                return

            async def confirm_owned() -> None:
                try:
                    await confirm()
                except Exception as error:
                    if not turn.uncertain:
                        raise
                    raise AIError(
                        ErrorCode.STORAGE_COMMIT_UNKNOWN,
                        safe_details={"phase": "pending_commit_readback"},
                    ) from error

            task = asyncio.create_task(
                confirm_owned(), name=f"ai-confirm-pending-{turn.execution.execution_id}",
            )
            _result, cancellation = await self._backend._await_checkpoint_task(
                task, label="pending confirmation", execution_id=turn.execution.execution_id,
            )
            if cancellation is not None:
                raise cancellation
