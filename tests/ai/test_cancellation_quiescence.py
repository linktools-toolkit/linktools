#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-owned cancellation quiescence behavior."""

from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
import asyncio
from types import SimpleNamespace
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.runtime._execution import (
    CancelEffectOutcome,
    DefaultExecutionService,
)
from linktools.ai.core import HandoffGate
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.runtime._pending_turn import _PendingExecutionTurns
from linktools.ai.task import DefaultTaskGraphService
from linktools.ai.task._local import LocalTaskGraphLauncher


class _ExecutionRecords:
    def __init__(self, current: object) -> None:
        self.current = current
        self.state_store = self

    async def read(self, operation: Callable[[object], Awaitable[object]]) -> object:
        return await operation(self)

    async def get(self, execution_id: str, *, tenant_id: str) -> object:
        del execution_id, tenant_id
        return self.current


class _LiveBroker:
    async def close_shared(self) -> None:
        pass

    def complete(self, execution_id: str) -> None:
        del execution_id


class _Executor:
    @property
    def pending_background_tasks(self) -> tuple[asyncio.Task[object], ...]:
        return ()


def _local_backend(current: object) -> LocalExecutionBackend:
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend._execution_buffer = None
    backend._run_store = None
    backend._execution = SimpleNamespace(executions=_ExecutionRecords(current))
    backend._tenant_id = "tenant"
    backend._pending_turns = _PendingExecutionTurns()
    backend.turn_lifecycle.monitors = {}
    backend.turn_lifecycle.owners = {}
    backend._tasks = {}
    backend._worker_failures = {}
    backend._captured_usage = {}
    backend._terminal_events = {}
    backend._approval_pause_segments = {}
    backend._agent_run_only_worker_exits = set()
    backend._repository_instruction_provenance = {}
    backend._checkpoint_tasks = set()
    backend._execution_durable_tasks = {}
    backend._handoff_scopes = {}
    backend._worker_cancel_requests = set()
    backend._worker_shutdown_requests = set()
    backend._recovery_reconcile_tasks = {}
    backend._recovery_enabled = False
    backend._live_broker = _LiveBroker()
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=backend._pending_turns, buffer=None, broker=backend._live_broker,
        events=None, tenant_id="tenant",
    )
    backend._executor = _Executor()
    backend._subagent_dispatcher = None
    backend._accepting = True
    backend._worker_completed = None
    return backend


def _execution_service() -> DefaultExecutionService:
    service = object.__new__(DefaultExecutionService)
    service._handoff = HandoffGate()
    service._admission_tasks = set()
    service._cancel_tasks = set()
    service._detached_cancel_finalizers = set()
    service._detached_cancel_failure = None
    service._schedule_metric_delivery = None
    return service


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", (False, True))
async def test_worker_completion_cleanup_is_owned_until_close(fail: bool) -> None:
    backend = _local_backend(SimpleNamespace(status=ExecutionStatus.CANCELLED))
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    failure = AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)

    async def completed(execution_id: str) -> None:
        assert execution_id == "execution"
        assert not backend.owns_execution(execution_id, tenant_id="tenant")
        cleanup_started.set()
        await release_cleanup.wait()
        if fail:
            raise failure

    async def worker() -> None:
        pass

    backend._worker_completed = completed
    task = asyncio.create_task(worker())
    backend._tasks["execution"] = task
    task.add_done_callback(lambda done: backend._task_done("execution", done))
    await cleanup_started.wait()
    close = asyncio.create_task(backend.close())
    await asyncio.sleep(0)
    assert not close.done()
    release_cleanup.set()
    if fail:
        with pytest.raises(AIError) as caught:
            await close
        assert caught.value.code is failure.code
        assert backend._worker_failures
    else:
        await close
        assert backend._checkpoint_tasks == set()


@pytest.mark.asyncio
async def test_failed_pending_cleanup_finishes_before_close_reports_worker_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _local_backend(None)
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_finished = asyncio.Event()
    close_started = asyncio.Event()
    turn = SimpleNamespace(uncertain=False)
    failure = AIError(ErrorCode.STORAGE_CONFLICT)

    async def cleanup(pending: object, *, forget: bool = False) -> None:
        assert pending is turn
        if not forget:
            cleanup_started.set()
            await release_cleanup.wait()
            cleanup_finished.set()

    async def settle_all() -> None:
        close_started.set()

    async def close_shared() -> None:
        assert cleanup_finished.is_set()

    async def worker() -> None:
        raise failure

    monkeypatch.setattr(backend._pending_turns, "get", lambda *_args, **_kwargs: turn)
    monkeypatch.setattr(backend._pending_turns, "fail", lambda *_args: None)
    monkeypatch.setattr(backend._pending_turns, "settle_all", settle_all)
    monkeypatch.setattr(backend.pending_execution_ops, "cleanup_failed_pending_turn", cleanup)
    monkeypatch.setattr(backend._live_broker, "close_shared", close_shared)
    task = asyncio.create_task(worker())
    backend._tasks["execution"] = task
    task.add_done_callback(lambda done: backend._task_done("execution", done))
    await cleanup_started.wait()
    close = asyncio.create_task(backend.close())
    try:
        await close_started.wait()
        # The close task runs through its first drain before this waiter resumes.
        assert not close.done()
    finally:
        release_cleanup.set()
        with pytest.raises(AIError) as caught:
            await close
        assert caught.value.code is ErrorCode.STORAGE_CONFLICT
    assert cleanup_finished.is_set()


@pytest.mark.asyncio
async def test_worker_completion_does_not_claim_unrequested_or_held_handoff() -> None:
    gate = HandoffGate[str, None]()
    assert await gate.claim_requested_release("execution") is None
    assert gate._states == {}
    await gate.acquire_hold("execution", "dependency")
    state, owner = await gate.request_release("execution")
    assert owner is False
    assert await gate.claim_requested_release("execution") is None
    released, owner = await gate.release_hold("execution", "dependency")
    assert released is state and owner is True
    await gate.finish_release("execution", state, succeeded=True)
    assert gate._states == {}


@pytest.mark.asyncio
async def test_local_checkpoint_wait_settles_owned_commit_before_restoring_cancellation() -> None:
    backend = _local_backend(SimpleNamespace())
    started = asyncio.Event()
    release = asyncio.Event()

    async def commit() -> str:
        started.set()
        await release.wait()
        return "committed"

    owned = asyncio.create_task(commit())
    caller = asyncio.create_task(
        backend._await_checkpoint_task(
            owned,
            label="test",
            execution_id="execution",
        )
    )
    await started.wait()
    caller.cancel()
    await asyncio.sleep(0)

    assert not caller.done()
    assert not owned.done()

    release.set()
    value, cancellation = await caller
    assert value == "committed"
    assert isinstance(cancellation, asyncio.CancelledError)
    assert backend._checkpoint_tasks == set()
    assert backend._execution_durable_tasks.get("execution", set()) == set()


@pytest.mark.asyncio
async def test_local_cancel_waits_for_owned_worker_durable_settlement() -> None:
    current = SimpleNamespace(
        execution_id="execution",
        tenant_id="tenant",
        status=ExecutionStatus.CANCELLING,
        requires_task_invocation_capture=False,
    )
    backend = _local_backend(current)
    cancelled = asyncio.Event()
    release = asyncio.Event()

    async def worker() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
            backend._execution.executions.current = SimpleNamespace(
                execution_id="execution",
                tenant_id="tenant",
                status=ExecutionStatus.CANCELLED,
            )
            raise

    async with asyncio.TaskGroup() as tasks:
        worker_task = tasks.create_task(worker())
        backend._tasks["execution"] = worker_task
        cancel_task = tasks.create_task(backend.cancel(current))

        await cancelled.wait()
        await asyncio.sleep(0)
        assert not cancel_task.done()

        release.set()
        assert await cancel_task is CancelEffectOutcome.CONFIRMED
        assert backend._tasks == {}
        assert backend._execution.executions.current.status is ExecutionStatus.CANCELLED


@pytest.mark.asyncio
async def test_local_cancel_does_not_repeat_cancel_during_owned_cleanup() -> None:
    current = SimpleNamespace(
        execution_id="execution",
        tenant_id="tenant",
        status=ExecutionStatus.CANCELLING,
        requires_task_invocation_capture=False,
    )
    backend = _local_backend(current)
    first_cancel = asyncio.Event()
    release = asyncio.Event()
    cancellation_count = 0

    async def worker() -> None:
        nonlocal cancellation_count
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_count += 1
            first_cancel.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancellation_count += 1
                raise
            backend._execution.executions.current = SimpleNamespace(
                execution_id="execution",
                tenant_id="tenant",
                status=ExecutionStatus.CANCELLED,
            )
            raise

    async with asyncio.TaskGroup() as tasks:
        worker_task = tasks.create_task(worker())
        backend._tasks["execution"] = worker_task
        first = tasks.create_task(backend.cancel(current))
        await first_cancel.wait()

        second = tasks.create_task(backend.cancel(current))
        await asyncio.sleep(0)
        assert not first.done()
        assert not second.done()
        assert cancellation_count == 1

        release.set()
        assert await first is CancelEffectOutcome.CONFIRMED
        assert await second is CancelEffectOutcome.CONFIRMED
        assert cancellation_count == 1


@pytest.mark.asyncio
async def test_local_close_drains_owned_worker_and_finalizer_before_guarding_background_work() -> None:
    current = SimpleNamespace(
        execution_id="execution",
        tenant_id="tenant",
        status=ExecutionStatus.STARTED,
    )
    backend = _local_backend(current)
    worker_cancelled = asyncio.Event()
    release_worker = asyncio.Event()
    finalizer_started = asyncio.Event()
    release_finalizer = asyncio.Event()

    async def worker() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            worker_cancelled.set()
            await release_worker.wait()
            raise

    async def finalizer() -> None:
        finalizer_started.set()
        await release_finalizer.wait()

    worker_task = asyncio.create_task(worker())
    backend._tasks["execution"] = worker_task
    finalizer_task = asyncio.create_task(finalizer())

    class Executor:
        @property
        def pending_background_tasks(self) -> tuple[asyncio.Task[object], ...]:
            return () if finalizer_task.done() else (finalizer_task,)

    backend._executor = Executor()
    close_task = asyncio.create_task(backend.close())

    await worker_cancelled.wait()
    await finalizer_started.wait()
    await asyncio.sleep(0)
    assert not close_task.done()

    release_worker.set()
    await asyncio.sleep(0)
    assert not close_task.done()

    release_finalizer.set()
    await close_task


@pytest.mark.asyncio
async def test_local_close_drains_recovery_required_worker_without_cancelling_it() -> None:
    current = SimpleNamespace(
        execution_id="execution",
        tenant_id="tenant",
        status=ExecutionStatus.RECOVERY_REQUIRED,
    )
    backend = _local_backend(current)
    worker_started = asyncio.Event()
    release_worker = asyncio.Event()
    worker_cancelled = asyncio.Event()

    async def worker() -> None:
        worker_started.set()
        try:
            await release_worker.wait()
        except asyncio.CancelledError:
            worker_cancelled.set()
            raise

    worker_task = asyncio.create_task(worker())
    backend._tasks["execution"] = worker_task
    close_task = asyncio.create_task(backend.close())

    await worker_started.wait()
    await asyncio.sleep(0)
    assert not close_task.done()
    assert not worker_task.done()
    assert not worker_cancelled.is_set()
    assert backend._worker_shutdown_requests == set()

    release_worker.set()
    await close_task

    assert not worker_cancelled.is_set()
    assert backend._worker_shutdown_requests == set()
    assert backend._tasks == {}


@pytest.mark.asyncio
async def test_execution_service_caller_cancel_detaches_owned_finalizer_until_preflight() -> None:
    service = _execution_service()
    started = asyncio.Event()
    release = asyncio.Event()

    async def finalizer(execution_id: str, request: object, *, capture_metric: object) -> object:
        del execution_id, request, capture_metric
        started.set()
        await release.wait()
        return SimpleNamespace(cancelled=True)

    service._cancel_finalizer_with_handoff = finalizer
    request = SimpleNamespace(principal=SimpleNamespace(tenant_id="tenant"))
    caller = asyncio.create_task(service.cancel("execution", request))
    await started.wait()
    caller.cancel()

    with pytest.raises(asyncio.CancelledError):
        await caller

    preflight = asyncio.create_task(service.preflight_close())
    await asyncio.sleep(0)
    assert not preflight.done()

    release.set()
    await preflight
    assert service._detached_cancel_finalizers == set()


@pytest.mark.asyncio
async def test_execution_service_preflight_surfaces_detached_cancel_failure() -> None:
    service = _execution_service()

    async def fail() -> object:
        raise RuntimeError("cancel finalizer failed")

    task = asyncio.create_task(fail())
    service._detach_cancel_finalizer(task, "execution")
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0)

    with pytest.raises(AIError) as error:
        await service.preflight_close()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert error.value.safe_details["phase"] == "execution_cancel_finalizer"


@pytest.mark.asyncio
async def test_task_service_drains_owned_finalizers_before_preflight() -> None:
    service = object.__new__(DefaultTaskGraphService)
    release = asyncio.Event()

    async def finalizer() -> None:
        await release.wait()

    task = asyncio.create_task(finalizer())
    service._detached_finalizers = {task}
    service._detached_finalizer_failure = None

    drain = asyncio.create_task(service.drain_owned_finalizers())
    await asyncio.sleep(0)
    assert not drain.done()

    release.set()
    await drain
    await service.preflight_close()


@pytest.mark.asyncio
async def test_task_service_preflight_surfaces_detached_finalizer_failure() -> None:
    service = object.__new__(DefaultTaskGraphService)
    service._detached_finalizers = set()
    service._detached_finalizer_failure = None

    async def fail() -> None:
        raise RuntimeError("finalizer failed")

    task = asyncio.create_task(fail())
    service._detach_finalizer(task, "graph")
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0)

    with pytest.raises(AIError) as error:
        await service.preflight_close()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert error.value.safe_details["phase"] == "task_service_finalizer"


@pytest.mark.asyncio
async def test_task_launcher_shutdown_drains_runner_owned_cancellation_cleanup() -> None:
    release = asyncio.Event()

    async def cleanup() -> None:
        await release.wait()

    cleanup_task = asyncio.create_task(cleanup())

    class Runner:
        @property
        def pending_background_tasks(self) -> tuple[asyncio.Task[object], ...]:
            return () if cleanup_task.done() else (cleanup_task,)

        @property
        def pending_cancelled_tasks(self) -> tuple[asyncio.Task[object], ...]:
            return ()

        @property
        def background_failure(self) -> None:
            return None

    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._hold_cleanup_failure = None
    launcher._accepting = True
    launcher._graphs = {}
    launcher._lock = asyncio.Lock()
    launcher._runner = Runner()

    shutdown = asyncio.create_task(launcher.shutdown())
    await asyncio.sleep(0)
    assert not shutdown.done()

    release.set()
    await shutdown


@pytest.mark.asyncio
async def test_task_launcher_shutdown_drains_runner_cancelled_leftover() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def cleanup() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()

    task = asyncio.create_task(cleanup())
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)

    class Runner:
        @property
        def pending_background_tasks(self) -> tuple[asyncio.Task[object], ...]:
            return ()

        @property
        def pending_cancelled_tasks(self) -> tuple[asyncio.Task[object], ...]:
            return () if task.done() else (task,)

        @property
        def background_failure(self) -> None:
            return None

    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._hold_cleanup_failure = None
    launcher._accepting = True
    launcher._graphs = {}
    launcher._lock = asyncio.Lock()
    launcher._runner = Runner()

    shutdown = asyncio.create_task(launcher.shutdown())
    await asyncio.sleep(0)
    assert not shutdown.done()

    release.set()
    await shutdown
    assert task.done()


@pytest.mark.asyncio
async def test_execution_cancel_metric_wait_follows_finalizer_and_consumer_release() -> None:
    service = _execution_service()
    consumers = 0
    handoff_done = False
    metric_entered = asyncio.Event()
    metric_tasks: list[asyncio.Task[object] | None] = []
    committed = False

    @asynccontextmanager
    async def consumer(execution_id: str, tenant_id: str) -> AsyncIterator[None]:
        nonlocal consumers
        consumers += 1
        try:
            yield
        finally:
            consumers -= 1

    async def deliver() -> None:
        assert consumers == 0
        assert handoff_done
        metric_tasks.append(asyncio.current_task())
        metric_entered.set()
        await asyncio.Event().wait()

    async def cancel_authorized(execution_id: str, request: object, *,
                                capture_metric: Callable[[Callable[[], Awaitable[None]]], None]) -> object:
        nonlocal committed
        if not committed:
            committed = True
            capture_metric(deliver)
        return SimpleNamespace(cancelled=True)

    async def handoff(execution_id: str, tenant_id: str) -> None:
        nonlocal handoff_done
        handoff_done = True

    service.execution_consumer = consumer
    service.cancel_authorized = cancel_authorized
    service.request_handoff_if_terminal = handoff
    request = SimpleNamespace(principal=SimpleNamespace(tenant_id="tenant"))
    caller = asyncio.create_task(service.cancel("execution", request))
    await asyncio.wait_for(metric_entered.wait(), timeout=1)
    assert metric_tasks == [caller]
    assert committed
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    repeated = await service.cancel("execution", request)
    assert repeated.cancelled
    assert len(metric_tasks) == 1
    assert service._detached_cancel_finalizers == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_count", (1, 2))
async def test_detached_execution_cancel_finalizer_does_not_deliver_metrics(cancel_count: int) -> None:
    service = _execution_service()
    entered = asyncio.Event()
    release = asyncio.Event()
    handoff_done = asyncio.Event()
    delivered = False

    async def deliver() -> None:
        nonlocal delivered
        delivered = True

    async def cancel_authorized(execution_id: str, request: object, *,
                                capture_metric: Callable[[Callable[[], Awaitable[None]]], None]) -> object:
        entered.set()
        await release.wait()
        capture_metric(deliver)
        return SimpleNamespace(cancelled=True)

    async def handoff(execution_id: str, tenant_id: str) -> None:
        handoff_done.set()

    service.cancel_authorized = cancel_authorized
    service.request_handoff_if_terminal = handoff
    request = SimpleNamespace(principal=SimpleNamespace(tenant_id="tenant"))
    caller = asyncio.create_task(service.cancel("execution", request))
    await asyncio.wait_for(entered.wait(), timeout=1)
    for _ in range(cancel_count):
        caller.cancel()
        await asyncio.sleep(0)
    with pytest.raises(asyncio.CancelledError):
        await caller
    release.set()
    await asyncio.wait_for(service.preflight_close(), timeout=1)
    assert handoff_done.is_set()
    assert not delivered
