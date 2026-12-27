#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local runtime turn ownership and lifecycle."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar
from linktools.core import environ
from ..core import (
    ExecutionStatus,
    Principal,
    canonical_sha256,
)
from ..errors import AIError, ErrorCode
from ..storage import (
    TurnCoordination,
    TurnScope,
)
from ._execution import _GroupedTurnStart
from ._tool_boundary import _NativeDelegateInterruption
from ..session import SessionTurnNotice, project_tool_process_event
from ..execution import (
    ExecutionRecord,
    ExecutionHandle,
    ExecutionStartReservation,
    ExecutionStartReservationResult,
)
from ..persistence.contracts import ExecutionTerminalPublication
from ..persistence.runs import RuntimeAgentRunStore
from ..persistence.state import Observed
from ._turn_owner import _ChildWorkerScope, _OwnedNativeParent, _OwnedExecutionTurn

if TYPE_CHECKING:
    from ..persistence.turns import SessionTurnKey, SqlSessionTurns
    from ..persistence.contracts import ExecutionStartReceipt, TaskRepository
    from ..execution import ExecutionTerminalCommitResult
    from ._agent_executor import DurableBoundary
    from ..task import TaskLease
    from ._regenerable_turn import _AttachedGraphTurn
    from ._native_subagent import NativeSubagentAdmission
    from ._local import LocalExecutionBackend
    from ._pending_turn import _PendingExecutionTurn

_logger = environ.get_logger("ai.runtime.local")

_TurnActionT = TypeVar("_TurnActionT")


class _RuntimeTurnLifecycle:
    """Own installed turns, parent/child ownership and monitoring lifetime."""

    def __init__(self, backend: "LocalExecutionBackend") -> None:
        self._backend = backend
        self.owners: dict[str, _OwnedExecutionTurn] = {}
        self.native_parents: dict[str, _OwnedNativeParent] = {}
        self.monitors: dict[str, asyncio.Task[None]] = {}
        self.observers: set[Callable[[SessionTurnNotice], None]] = set()

    def begin_native_child_stop(self, key: "SessionTurnKey", generation: int) -> None:
        """Start draining children independently of the parent provider's cancellation."""
        parent = self.native_parents.get(key.turn_id)
        if parent is None or parent.key != key or parent.generation != generation:
            return
        parent.stopping = True
        if parent.child_stop is None:
            parent.child_stop = asyncio.create_task(
                parent.stop_children(), name=f"ai-native-child-stop-{key.turn_id}",
            )

    @asynccontextmanager
    async def canonical_subagent_parent(
        self, key: "SessionTurnKey", generation: int, principal: Principal,
        *, stop_children: Callable[[], Awaitable[frozenset[str] | None]],
    ) -> AsyncIterator[_OwnedNativeParent]:
        """Stop durable children before abandoning their local owners on explicit cancellation."""
        identity = key.turn_id
        if principal.tenant_id != self._backend._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if identity in self.native_parents or identity in self.owners:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        parent = _OwnedNativeParent(key, generation, principal, stop_children)
        self.native_parents[identity] = parent
        waiting_for_stop = False
        try:
            yield parent
        except (_NativeDelegateInterruption, asyncio.CancelledError) as error:
            self.begin_native_child_stop(key, generation)
            assert parent.child_stop is not None
            waiting_for_stop = True
            children, _ = await self._backend._await_checkpoint_task(parent.child_stop, label="native child stop")
            if (isinstance(error, _NativeDelegateInterruption)
                    and children is not None and error.call_id in children):
                raise asyncio.CancelledError from error
            raise
        finally:
            parent.stopping = True
            try:
                if parent.child_stop is not None and not waiting_for_stop:
                    await self._backend._await_checkpoint_task(parent.child_stop, label="native child stop")
            finally:
                self.stop_child_workers(parent)
                drain = asyncio.create_task(self.drain_child_workers(parent), name=f"ai-native-child-drain-{identity}")
                try:
                    _, interrupted = await self._backend._await_checkpoint_task(drain, label="native child drain")
                finally:
                    self.native_parents.pop(identity)
            if interrupted is not None:
                raise interrupted

    def parent_turn(
        self, reservation: ExecutionStartReservation, native: "NativeSubagentAdmission | None" = None,
    ) -> "_OwnedExecutionTurn | _OwnedNativeParent | None":
        if native is None:
            return self.parent_execution_turn(reservation.execution, reservation.parent_producer_generation)
        native.require_child(reservation.execution, native.principal, reservation.parent_producer_generation)
        parent = self.native_parents.get(native.key.turn_id)
        if (parent is None or parent.stopping or
                (parent.key, parent.generation, parent.principal) != (native.key, native.generation, native.principal)):
            raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "subagent_parent_unavailable"})
        return parent

    def parent_execution_turn(
        self, execution: ExecutionRecord, parent_generation: int | None,
    ) -> _OwnedExecutionTurn | None:
        parent_id = execution.parent_execution_id
        if parent_id is None:
            return None
        parent = self.owners.get(parent_id)
        if (parent is None or parent.stopping or parent.producer_generation is None
                or parent.producer_generation != parent_generation):
            raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "subagent_parent_unavailable"})
        self.require_dispatch(parent)
        return parent

    def require_dispatch(self, owner: "_OwnedExecutionTurn | _OwnedNativeParent") -> None:
        if isinstance(owner, _OwnedNativeParent):
            if owner.stopping or self.native_parents.get(owner.key.turn_id) is not owner:
                raise asyncio.CancelledError
            return
        if (owner.stopping
                or self.owners.get(owner.reservation.execution.execution_id) is not owner):
            raise asyncio.CancelledError
        if owner.scope is not None:
            try:
                owner.scope.require_active()
            except AIError as error:
                self.stop_owned_turn(owner)
                raise asyncio.CancelledError from error

    def require_pending_producer(
        self, execution_id: str, generation: int, allow_cancelling: bool,
    ) -> bool:
        owner = self.owners.get(execution_id)
        if owner is not None and not allow_cancelling:
            self.require_dispatch(owner)
        turn = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
        if turn is None or turn.committed is not None:
            return False
        turn.require_active(generation, allow_cancelling=allow_cancelling)
        if owner is None or owner.scope is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if allow_cancelling:
            owner.scope.require_active()
        elif owner.cancel_requested:
            raise AIError(ErrorCode.EXECUTION_CANCELLED)
        return True

    def check_pending_lease(self, turn: "_PendingExecutionTurn", *, allow_cancelled: bool) -> None:
        owner = self.owners.get(turn.execution.execution_id)
        if owner is None or owner.scope is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        owner.scope.require_active()
        if not allow_cancelled and (owner.cancel_requested
                                    or turn.execution.status is ExecutionStatus.CANCELLING):
            raise asyncio.CancelledError

    async def run_turn(
        self, reservation: ExecutionStartReservation, principal: Principal,
        admit: Callable[[TurnCoordination | None], Awaitable[ExecutionHandle]],
        grouped: _GroupedTurnStart | None = None, *, _existing_owner: bool = False,
        _native_parent: "NativeSubagentAdmission | None" = None,
        _graph_claim: "tuple[_AttachedGraphTurn, SqlSessionTurns, Observed[ExecutionRecord], Callable[..., None], Callable[[_AttachedGraphTurn], None], TaskRepository, TaskLease] | None" = None,
    ) -> ExecutionHandle:
        if _native_parent is not None:
            _native_parent.require_child(reservation.execution, principal, reservation.parent_producer_generation)
        parent = self.parent_turn(reservation, _native_parent)
        admission = asyncio.get_running_loop().create_future()
        entered = asyncio.get_running_loop().create_future() if parent is not None else None
        if parent is not None:
            parent.admissions.add(entered)
        task = asyncio.create_task(
            self.turn_lifetime(reservation, principal, admit, admission, parent, entered, grouped, existing_owner=_existing_owner, graph_claim=_graph_claim, native_parent=_native_parent),
            name=f"ai-turn-owner-{reservation.execution.execution_id}",
        )
        self._backend._track_checkpoint_task(task, "turn_lifetime")
        return await asyncio.shield(admission)

    async def run_owned_action(
        self, execution: ExecutionRecord, parent_generation: int | None,
        action: Callable[[], Awaitable[_TurnActionT]], *, native_parent: "NativeSubagentAdmission | None" = None,
    ) -> _TurnActionT:
        identity = await self._backend._recovery_idempotency(execution)
        result: list[_TurnActionT] = []

        async def admit(coordination: TurnCoordination | None) -> ExecutionHandle:
            if coordination is not None and coordination.lease is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "turn_recovery_busy"})
            result.append(await action())
            return ExecutionHandle(execution.execution_id)

        await self.run_turn(ExecutionStartReservation(
            execution, identity, parent_producer_generation=parent_generation,
        ), Principal(execution.principal_id, self._backend._tenant_id, execution.principal_kind), admit,
            _existing_owner=True, _native_parent=native_parent)
        return result[0]

    async def run_existing_turn(
        self, execution: ExecutionRecord, parent_producer_generation: int | None,
        action: Callable[[], Awaitable[None]],
    ) -> None:
        owner = self.owners.get(execution.execution_id)
        if owner is not None:
            if owner.lifetime is asyncio.current_task():
                self.parent_turn(owner.reservation, owner.native_parent)
                self.require_dispatch(owner)
                await action()
                return
            if (owner.stopping
                    or owner.reservation.parent_producer_generation != parent_producer_generation):
                raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "turn_recovery_busy"})
            self.parent_turn(owner.reservation, owner.native_parent)
            self.require_dispatch(owner)
            entered = asyncio.get_running_loop().create_future()
            owner.admissions.add(entered)
            try:
                if owner.admitting:
                    assert owner.admission is not None
                    await asyncio.shield(owner.admission)
                self.require_dispatch(owner)
                await action()
            finally:
                entered.set_result(None)
                owner.admissions.discard(entered)
            return
        await self.run_owned_action(execution, parent_producer_generation, action)

    async def run_recovery_turn(
        self, execution_id: str, action: Callable[[], Awaitable[_TurnActionT]],
    ) -> _TurnActionT:
        owner = self.owners.get(execution_id)
        if owner is not None:
            if (owner.lifetime is asyncio.current_task()
                    or self._backend._tasks.get(execution_id) is asyncio.current_task()):
                self.require_dispatch(owner)
                return await action()
            if owner.admitting or self._backend.worker_installed(execution_id):
                raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "turn_recovery_busy"})
            await owner.closed.wait()
        execution = await self._backend.load_execution(execution_id, tenant_id=self._backend._tenant_id)
        if execution is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        parent_generation = None
        if execution.parent_execution_id is not None:
            parent = self.owners.get(execution.parent_execution_id)
            # Approval may continue a delegation held by this exact live parent.
            # A cold scan or replacement parent must first explicitly replay it.
            if (parent is None or execution_id not in parent.delegated_children
                    or parent.producer_generation is None):
                raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "subagent_parent_unavailable"})
            self.require_dispatch(parent)
            parent_generation = parent.producer_generation
        return await self.run_owned_action(execution, parent_generation, action)

    async def resume_subagent(self, execution: ExecutionRecord, parent_generation: int) -> None:
        # Validate the caller's exact parent before touching any child owner.
        parent = self.parent_execution_turn(execution, parent_generation)
        if parent is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        entered = asyncio.get_running_loop().create_future()
        parent.admissions.add(entered)
        try:
            current = await self._backend.load_execution(execution.execution_id, tenant_id=self._backend._tenant_id)
            self.require_dispatch(parent)
            if current is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "subagent_resume", "reason": "child_execution_missing"},
                )
            if current.status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED,
                                  ExecutionStatus.CANCELLED, ExecutionStatus.CANCELLING,
                                  ExecutionStatus.FINALIZING}:
                return
            owner = self.owners.get(current.execution_id)
            if owner is not None:
                if not owner.stopping and owner.reservation.parent_producer_generation == parent_generation:
                    self.require_dispatch(owner)
                    return
                self.stop_owned_turn(owner)
                await owner.closed.wait()
                self.require_dispatch(parent)

            async def resume() -> None:
                latest = await self._backend.load_execution(current.execution_id, tenant_id=self._backend._tenant_id)
                self.require_dispatch(parent)
                if latest is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_resume", "reason": "latest_execution_missing"},
                    )
                if latest.status is ExecutionStatus.WAITING_DEFERRED:
                    await self._backend._reconcile_deferred_owned(latest.execution_id, tenant_id=self._backend._tenant_id)
                elif latest.status in {ExecutionStatus.STARTED, ExecutionStatus.RECOVERY_REQUIRED}:
                    await self._backend._recovery_coordinator.recover_execution(
                        latest.execution_id, tenant_id=self._backend._tenant_id, expected_revision=latest.revision,
                    )

            await self.run_owned_action(current, parent_generation, resume)
        finally:
            entered.set_result(None)
            parent.admissions.discard(entered)

    async def turn_lifetime(
        self, reservation: ExecutionStartReservation, principal: Principal,
        admit: Callable[[TurnCoordination | None], Awaitable[ExecutionHandle]],
        admission: asyncio.Future[ExecutionHandle], parent: "_OwnedExecutionTurn | _OwnedNativeParent | None",
        entered: asyncio.Future[None] | None, grouped: _GroupedTurnStart | None,
        *, existing_owner: bool = False,
        native_parent: "NativeSubagentAdmission | None" = None,
        graph_claim: "tuple[_AttachedGraphTurn, SqlSessionTurns, Observed[ExecutionRecord], Callable[..., None], Callable[[_AttachedGraphTurn], None], TaskRepository, TaskLease] | None" = None,
    ) -> None:
        execution = reservation.execution
        identity = reservation.idempotency
        coordinator = None if graph_claim is not None else self._backend._pending_turns.coordination
        owner: _OwnedExecutionTurn | None = None

        def finish_admission() -> None:
            if entered is not None and not entered.done():
                entered.set_result(None)
                assert parent is not None
                parent.admissions.discard(entered)

        async def execute(coordination: TurnCoordination | None, scope: TurnScope | None) -> None:
            nonlocal owner
            if grouped is not None and grouped.receipt is not None and not grouped.receipt.created:
                result = await admit(coordination)
                if not admission.done():
                    admission.set_result(result)
                return
            if coordinator is not None and coordination is None:
                raise AIError(ErrorCode.SESSION_BUSY)
            if parent is not None:
                self.require_dispatch(parent)
            if coordination is not None and coordination.lease is None:
                result = await admit(coordination)
                if not admission.done():
                    admission.set_result(result)
                return
            if scope is not None:
                scope.require_active()
            if execution.execution_id in self.owners or execution.execution_id in self.native_parents:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            owner = _OwnedExecutionTurn(reservation, coordination, principal, scope=scope,
                                        lifetime=asyncio.current_task(), admission=admission, native_parent=native_parent)
            if graph_claim is not None:
                (owner.graph_turn, owner.graph_turns, owner.observed, owner.graph_terminal_notice,
                 owner.graph_producer_stopped, graph_task_repository, graph_task_lease) = graph_claim
                owner.graph_wait_owner = (graph_task_repository, graph_task_lease)
                owner.producer_generation = execution.producer_generation
            self.owners[execution.execution_id] = owner
            if grouped is not None:
                self._backend._capture_reserved_start(owner, grouped.receipt)
            if parent is not None:
                parent.children[execution.execution_id] = owner
                parent.delegated_children.add(execution.execution_id)
                if isinstance(parent, _OwnedNativeParent) and native_parent is not None:
                    parent.child_approvals[execution.execution_id] = native_parent
            if scope is not None or graph_claim is not None:
                watch = self.watch_turn(owner) if graph_claim is None else self._backend.graph_execution.watch(owner)
                monitor = asyncio.create_task(watch, name=f"ai-turn-control-{execution.execution_id}")
                self.monitors[execution.execution_id] = monitor
            try:
                result = await admit(coordination)
                if not admission.done():
                    admission.set_result(result)
            except BaseException as error:
                # Joined starts must observe admission failure before drain
                # waits for their registered actions to leave this owner.
                if not admission.done():
                    admission.set_exception(error)
                raise
            finally:
                owner.admitting = False
                finish_admission()
                await self.drain_owned_turn(owner)

        try:
            if coordinator is None:
                await execute(None, None)
            else:
                # One compact composite fits Turn's request/session limits and preserves
                # boundaries when either raw identity contains a colon.
                request_key = canonical_sha256([identity.scope, identity.idempotency_key])
                session_key = (f"session:{execution.session_id}" if execution.session_id is not None
                               else f"request:{request_key}")
                owner_id = uuid.uuid4().hex
                if grouped is None:
                    enter = coordinator._enter_existing_owner if existing_owner else coordinator.enter
                    scope = enter(
                        session_key=session_key, request_key=request_key, request_digest=identity.request_digest,
                        execution_id=execution.execution_id, owner_id=owner_id,
                    )
                else:
                    def capture(receipt: ExecutionStartReservationResult) -> None:
                        grouped.receipt = receipt
                    scope = coordinator.enter_grouped_start(
                        self._backend._runtime_commands, reservation, grouped.session, session_key=session_key,
                        request_key=request_key, owner_id=owner_id, capture=capture,
                    )
                # A context may own ContextVars or a TaskGroup. Its task never changes.
                async with scope as coordination:
                    await execute(coordination, scope)
        except BaseException as error:
            if not admission.done():
                admission.set_exception(error)
            elif (not admission.cancelled() and admission.exception() is None
                  and not isinstance(error, asyncio.CancelledError)):
                self._backend._record_worker_failure(execution.execution_id, error)
        finally:
            finish_admission()
            if owner is not None:
                if self.owners.get(execution.execution_id) is owner:
                    self.owners.pop(execution.execution_id)
                owner.closed.set()
                if parent is not None and parent.children.get(execution.execution_id) is owner:
                    parent.children.pop(execution.execution_id)
                changed = self._backend._pending_turns.session_changed
                if owner.coordination is not None and execution.session_id is not None and changed is not None:
                    # Notify after the enclosing TurnScope releases its admission lease.
                    try:
                        changed(execution.session_id, tenant_id=principal.tenant_id)
                    except Exception as error:
                        _logger.warning("Session owner release notification failed: %s", type(error).__name__)

    def stop_child_workers(self, owner: _ChildWorkerScope) -> None:
        for child in tuple(owner.children.values()):
            self.stop_owned_turn(child)

    async def drain_child_workers(self, owner: _ChildWorkerScope) -> None:
        while owner.admissions:
            await asyncio.wait(tuple(owner.admissions))
        children = tuple(owner.children.values())
        if children:
            await asyncio.gather(*(child.closed.wait() for child in children))

    def stop_owned_turn(self, owner: _OwnedExecutionTurn) -> None:
        if owner.stopping:
            return
        owner.stopping = True
        execution_id = owner.reservation.execution.execution_id
        if self.owners.get(execution_id) is not owner:
            return
        scope = self._backend._handoff_scopes.get(execution_id)
        if scope is not None:
            scope.stop()
        self.stop_child_workers(owner)
        worker = self._backend._tasks.get(execution_id)
        if worker is not None and worker is not asyncio.current_task():
            self._backend._request_worker_shutdown(execution_id, worker)

    async def drain_owned_turn(self, owner: _OwnedExecutionTurn) -> None:
        execution_id = owner.reservation.execution.execution_id
        worker = self._backend._tasks.get(execution_id)
        if worker is not None:
            await self._backend._drain_worker_task(execution_id, worker)
        self.stop_owned_turn(owner)
        await self.drain_child_workers(owner)
        while True:
            recovery = self._backend._recovery_reconcile_tasks.get(execution_id)
            pending = tuple(task for task in (*self._backend._execution_task_map().get(execution_id, ()), recovery)
                            if task is not None and task is not asyncio.current_task() and not task.done())
            if not pending:
                break
            await asyncio.wait(pending)
        monitor = self.monitors.pop(execution_id, None)
        if monitor is not None:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
        # Monitor cancellation can leave an admitted durable operation settling.
        while True:
            pending = tuple(task for task in self._backend._execution_task_map().get(execution_id, ()) if not task.done())
            if not pending:
                break
            await asyncio.wait(pending)

    async def watch_turn(self, owner: _OwnedExecutionTurn) -> None:
        assert owner.scope is not None
        execution_id = owner.reservation.execution.execution_id
        promotion: asyncio.Task[None] | None = None
        try:
            while self.owners.get(execution_id) is owner:
                # Promotion is an upstream cache control hint, not lease policy.
                if (promotion is None and owner.reservation.execution.conversation
                        and self._backend._pending_turns.coordination.supports_pending_views):
                    promotion = asyncio.create_task(self.watch_pending_promotion(owner))
                signal = await owner.scope.wait_signal()
                if signal == "owner_lost":
                    error = AIError(ErrorCode.STORAGE_CONFLICT, safe_details={"phase": "turn_owner_lost"})
                    turn = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
                    if turn is not None:
                        self._backend._pending_turns.fail(turn, error)
                    self._backend._record_worker_failure(execution_id, error)
                    self.stop_owned_turn(owner)
                    return
                # Pending publication must see cancellation before its control
                # operation can wait for promotion on the same source boundary.
                owner.cancel_requested = True
                if self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id) is not None:
                    # Promotion may release the pending view before the source
                    # cancellation is written. Stop its worker while this owner
                    # still holds the accepted cancellation intent.
                    handoff = self._backend._handoff_scopes.get(execution_id)
                    if handoff is not None:
                        handoff.cancel_tools()
                    worker = self._backend._tasks.get(execution_id)
                    if worker is not None:
                        self._backend._request_worker_cancel(execution_id, worker)
                if self._backend._pending_cancel is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
                cancellation = asyncio.create_task(self.cancel_admitted_turn(owner))
                # Cancellation waits for the worker; it is not one of the
                # worker's durability tasks. Runtime shutdown still joins it.
                self._backend._track_checkpoint_task(cancellation, "turn_cancel")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._backend._record_worker_failure(execution_id, error, phase="turn_owner_lost")
            self.stop_owned_turn(owner)
        finally:
            if promotion is not None:
                promotion.cancel()
                await asyncio.gather(promotion, return_exceptions=True)

    async def cancel_admitted_turn(self, owner: _OwnedExecutionTurn) -> None:
        assert owner.admission is not None and self._backend._pending_cancel is not None
        try:
            await asyncio.shield(owner.admission)
        except asyncio.CancelledError:
            if owner.admission.done():
                return
            raise
        except Exception:
            return
        execution_id = owner.reservation.execution.execution_id
        if not owner.stopping and self.owners.get(execution_id) is owner:
            await self._backend._pending_cancel(execution_id, owner.principal)
            # A remote force cancel can settle the source before its signal
            # arrives. The idempotent API then returns without draining us.
            if self.owners.get(execution_id) is owner and self._backend.worker_installed(execution_id):
                await self._backend.cancel(owner.reservation.execution)

    async def watch_pending_promotion(self, owner: _OwnedExecutionTurn) -> None:
        coordinator = self._backend._pending_turns.coordination
        assert coordinator is not None
        execution_id = owner.reservation.execution.execution_id
        try:
            while not owner.stopping:
                await asyncio.sleep(3)
                if owner.admitting:
                    continue
                turn = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
                if turn is None:
                    return
                if not turn.committing and not turn.uncertain and owner.coordination is not None:
                    if await coordinator.promotion_requested(owner.coordination):
                        await self._backend.pending_execution_ops.promote_pending_execution(execution_id)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._backend._record_worker_failure(execution_id, error)
            self.stop_owned_turn(owner)

    async def require_tool_authority(self, execution_id: str, agent_run_id: str, *, authoritative: bool = False) -> None:
        """Check the current producer without promoting a replay-safe pending turn."""
        try:
            turn = self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id)
            if turn is not None:
                async with turn.boundary:
                    if self._backend._pending_turns.get(execution_id, tenant_id=self._backend._tenant_id) is turn:
                        if type(self._backend._run_store) is not RuntimeAgentRunStore:
                            self.check_pending_lease(turn, allow_cancelled=False)
                        await self._backend._run_store.require_active_producer(agent_run_id, authoritative=authoritative)
                        return
            await self._backend._run_store.require_active_producer(agent_run_id, authoritative=authoritative)
        except AIError as error:
            if error.code is ErrorCode.EXECUTION_CANCELLED:
                raise asyncio.CancelledError from error
            raise

    def local_admission(self, execution_id: str) -> asyncio.Future[ExecutionHandle] | None:
        owner = self.owners.get(execution_id)
        if owner is None or not owner.admitting or owner.stopping:
            return None
        return owner.admission

    def observe_turns(self, on_notice: Callable[[SessionTurnNotice], None]) -> Callable[[], None]:
        # A wrapper gives each subscription independent unsubscribe semantics.
        def callback(notice: SessionTurnNotice) -> None:
            on_notice(notice)

        self.observers.add(callback)
        return lambda: self.observers.discard(callback)

    def notify_admitted(self, owner: _OwnedExecutionTurn, result: "ExecutionStartReceipt") -> None:
        if (not self.observers or result.turn is None or result.session is None
                or result.session.active_execution_id != result.execution.execution_id):
            return
        if owner.scope is not None:
            try:
                owner.scope.require_active()
            except AIError:
                return
        owner.notice_admitted = True
        self.notify_turn(SessionTurnNotice("admitted", result.turn.session_id, result.execution.execution_id))

    def notify_tool(
        self, execution: ExecutionRecord, emission: "DurableBoundary", *,
        producer_generation: int, error_message: str | None,
    ) -> None:
        if not self.observers or execution.session_id is None or execution.parent_execution_id is not None:
            return
        owner = self.owners.get(execution.execution_id)
        if (owner is None or not owner.notice_admitted or owner.stopping
                or owner.producer_generation != producer_generation):
            return
        if owner.scope is not None:
            try:
                owner.scope.require_active()
            except AIError:
                return
        process = project_tool_process_event(emission.event_type.value, emission.payload)
        if process is not None:
            if error_message is not None:
                process = replace(process, error_message=error_message)
            self.notify_turn(SessionTurnNotice("tool", execution.session_id, execution.execution_id, process))

    def notify_terminal(self, committed: "ExecutionTerminalCommitResult", session_id: str | None) -> None:
        if (session_id is None or not self.observers or not isinstance(committed, ExecutionTerminalPublication)
                or not committed.session_released):
            return
        owner = self.owners.get(committed.execution.execution_id)
        if owner is not None and (owner.notice_admitted or owner.notice_recovery_terminal):
            owner.notice_admitted = owner.notice_recovery_terminal = False
            self.notify_turn(SessionTurnNotice("terminal", session_id, committed.execution.execution_id))

    def notify_turn(self, notice: SessionTurnNotice) -> None:
        for callback in tuple(self.observers):
            try:
                callback(notice)
            except (Exception, asyncio.CancelledError) as error:
                _logger.warning("Turn observer failed: %s", type(error).__name__)
