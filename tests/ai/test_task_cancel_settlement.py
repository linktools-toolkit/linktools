#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded graph cancellation preserves control and authoritative outcome ownership."""

import asyncio
from dataclasses import replace

import pytest

from linktools.ai.core import TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.task import TaskGraphState

from .test_unified_wait_contract import _Bundle


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [-1, float("nan"), float("inf"), True, "1"])
async def test_invalid_budget_precedes_control(timeout) -> None:
    bundle = await _Bundle.create()
    try:
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(settle_timeout_seconds=timeout)
        assert caught.value.code is ErrorCode.REQUEST_FIELD_INVALID
        assert not bundle.engine._cancel_settlements
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_zero_budget_does_not_activate_or_submit_control() -> None:
    bundle = await _Bundle.create()
    try:
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(settle_timeout_seconds=0)
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details == {
            "phase": "cancel_settlement", "graph_id": "graph", "reason": "deadline_unknown",
        }
        assert not bundle.engine._cancel_settlements
    finally:
        await bundle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.BLOCKED])
async def test_settlement_returns_actual_terminal_status(status) -> None:
    bundle = await _Bundle.create()
    try:
        requests = []

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            requests.append(request)
            bundle.graph.result = TaskGraphState(graph_id, status, (), (), 1)

        bundle.graph.cancel = cancel
        result = await bundle.graph_run.cancel(idempotency_key="intent", force=True, settle_timeout_seconds=1)
        assert result.status is status
        assert requests[0].idempotency_key == "intent"
        assert requests[0].force is True
        assert not bundle.engine._cancel_settlements
    finally:
        await bundle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [TaskStatus.RUNNING, TaskStatus.WAITING, TaskStatus.RECOVERY_REQUIRED])
async def test_settlement_rejects_nonterminal_wait_stops(status, monkeypatch) -> None:
    bundle = await _Bundle.create()
    try:
        bundle.graph.result = TaskGraphState("graph", status, (), (), 1)

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            return None

        bundle.graph.cancel = cancel
        result = await bundle.graph_run.cancel()
        assert result.status is status
        loop = asyncio.get_running_loop()
        now = loop.time()
        read_state = bundle.graph.state

        async def state(graph_id, *, principal):
            nonlocal now
            result = await read_state(graph_id, principal=principal)
            # Exhaust the budget only after the authoritative nonterminal read.
            now += 0.02
            return result

        bundle.graph.state = state
        with monkeypatch.context() as clock:
            clock.setattr(loop, "time", lambda: now)
            with pytest.raises(AIError) as caught:
                await bundle.graph_run.cancel(settle_timeout_seconds=0.01)
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details["reason"] == "deadline_nonterminal"
        assert caught.value.safe_details["graph_status"] == status.value
        assert bundle.graph.wait_calls == 0
        await asyncio.sleep(0)
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_deadline_before_readback_does_not_reuse_prior_state(monkeypatch) -> None:
    bundle = await _Bundle.create()
    try:
        bundle.graph.result = TaskGraphState("graph", TaskStatus.WAITING, (), (), 1)

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()

        bundle.graph.cancel = cancel
        result = await bundle.graph_run.cancel()
        assert result.status is TaskStatus.WAITING
        loop = asyncio.get_running_loop()
        now = loop.time()

        async def activate(graph_id, principal):
            nonlocal now
            now += 0.02

        bundle.engine._activate_graph = activate
        with monkeypatch.context() as clock:
            clock.setattr(loop, "time", lambda: now)
            with pytest.raises(AIError) as caught:
                await bundle.graph_run.cancel(settle_timeout_seconds=0.01)
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details["reason"] == "deadline_unknown"
        assert "graph_status" not in caught.value.safe_details
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_pending_control_remains_owned_and_closes_only_after_completion() -> None:
    bundle = await _Bundle.create()
    bundle.engine._observation_close_timeout_seconds = 0.01
    try:
        release = asyncio.Event()
        started = asyncio.Event()

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            started.set()
            await release.wait()

        bundle.graph.cancel = cancel
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(settle_timeout_seconds=0.01)
        assert started.is_set()
        assert caught.value.safe_details["reason"] == "control_pending"
        assert caught.value.safe_details["cleanup_pending"] is True
        assert bundle.graph.state_calls == 0
        with pytest.raises(AIError):
            await bundle.close()
        assert not bundle.storage_closed
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        await bundle.close()
        assert bundle.storage_closed
        assert bundle.graph.state_calls == 0
    finally:
        await bundle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["control", "readback"])
async def test_engine_close_drains_inflight_cancel_settlement(stage) -> None:
    bundle = await _Bundle.create()
    entered = asyncio.Event()
    cleaning = asyncio.Event()
    close_started = asyncio.Event()
    release = asyncio.Event()
    closing = None
    cancel_calls = 0

    async def cancel(graph_id, request, *, admission_guard=None):
        nonlocal cancel_calls
        admission_guard()
        cancel_calls += 1
        if stage == "control":
            entered.set()
            await release.wait()

    async def state(graph_id, *, principal):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cleaning.set()
            await release.wait()
        return TaskGraphState(graph_id, TaskStatus.CANCELLED, (), (), 1)

    bundle.graph.cancel = cancel
    bundle.graph.state = state
    caller = asyncio.create_task(bundle.graph_run.cancel(settle_timeout_seconds=30))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        if stage == "readback":
            await asyncio.wait_for(cleaning.wait(), timeout=1)

        (settlement,) = bundle.engine._cancel_settlements
        stop = settlement.stop

        def stop_observed():
            stop()
            close_started.set()

        settlement.stop = stop_observed
        closing = asyncio.create_task(bundle.close())
        await asyncio.wait_for(close_started.wait(), timeout=1)
        assert not settlement.task.done()
        assert not bundle.engine._close_task.done()
        assert not bundle.storage_closed

        release.set()
        await asyncio.wait_for(closing, timeout=1)
        assert bundle.storage_closed
        assert not bundle.engine._cancel_settlements
        assert cancel_calls == 1
    finally:
        release.set()
        if not caller.done():
            caller.cancel()
            await asyncio.gather(caller, return_exceptions=True)
        if closing is not None:
            await asyncio.gather(closing, return_exceptions=True)
        await bundle.close()


@pytest.mark.asyncio
async def test_late_control_failure_is_retained_by_runtime() -> None:
    bundle = await _Bundle.create()
    try:
        release = asyncio.Event()
        error = AIError(ErrorCode.AUTHORIZATION_DENIED)

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            await release.wait()
            raise error

        bundle.graph.cancel = cancel
        with pytest.raises(AIError):
            await bundle.graph_run.cancel(settle_timeout_seconds=0.01)
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        with pytest.raises(AIError) as caught:
            await bundle.close()
        assert caught.value is error
        assert not bundle.storage_closed
    finally:
        with pytest.raises(AIError) as close_error:
            await bundle.runtime.close()
        assert close_error.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
        assert bundle.engine.persistence.ready
        assert len(bundle.engine.persistence._task_owners) == 1


@pytest.mark.asyncio
async def test_activation_timeout_does_not_submit_later() -> None:
    bundle = await _Bundle.create()
    try:
        release = asyncio.Event()
        entered = asyncio.Event()

        class Engine:
            async def _activate_graph(self, graph_id, principal):
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    await release.wait()

        bundle.engine._activate_graph = Engine()._activate_graph
        run = bundle.graph_run
        with pytest.raises(AIError) as caught:
            await run.cancel(settle_timeout_seconds=0.01)
        assert entered.is_set()
        assert caught.value.safe_details["reason"] == "deadline_unknown"
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not bundle.engine._cancel_settlements
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["control", "state"])
async def test_control_and_authority_errors_are_not_reclassified(phase) -> None:
    bundle = await _Bundle.create()
    try:
        error = AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, "Simulated storage integrity failure")

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            if phase == "control":
                raise error

        async def state(graph_id, *, principal):
            raise error

        bundle.graph.cancel = cancel
        bundle.graph.state = state
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(settle_timeout_seconds=1)
        assert caught.value is error
        assert not bundle.engine._cancel_settlements
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_caller_cancellation_does_not_cancel_accepted_control() -> None:
    bundle = await _Bundle.create()
    try:
        started = asyncio.Event()
        release = asyncio.Event()

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            started.set()
            await release.wait()

        bundle.graph.cancel = cancel
        pending = asyncio.create_task(bundle.graph_run.cancel(settle_timeout_seconds=1))
        await started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert bundle.engine._cancel_settlements
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_caller_cancellation_during_activation_never_submits_later() -> None:
    bundle = await _Bundle.create()
    try:
        entered = asyncio.Event()
        release = asyncio.Event()

        class Engine:
            async def _activate_graph(self, graph_id, principal):
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    await release.wait()

        bundle.engine._activate_graph = Engine()._activate_graph
        run = bundle.graph_run
        pending = asyncio.create_task(run.cancel(settle_timeout_seconds=10))
        await entered.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not bundle.engine._cancel_settlements
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["deadline", "caller"])
@pytest.mark.parametrize("swallow", [False, True])
async def test_authorization_before_handoff_cannot_admit_after_stop(stop, swallow) -> None:
    from linktools.ai.task._service_impl import DefaultTaskGraphService

    bundle = await _Bundle.create()
    try:
        service = object.__new__(DefaultTaskGraphService)
        entered = asyncio.Event()
        release = asyncio.Event()
        finalizers = []

        async def authorize(*args, **kwargs):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                if not swallow:
                    raise
                await release.wait()

        async def finalize(*args):
            finalizers.append(args)

        service._authorize_graph = authorize
        service._cancel_finalizer = finalize
        bundle.graph.cancel = service.cancel
        pending = asyncio.create_task(bundle.graph_run.cancel(
            settle_timeout_seconds=0.02 if stop == "deadline" else 10,
        ))
        await entered.wait()
        if stop == "caller":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            with pytest.raises(AIError) as caught:
                await pending
            assert caught.value.safe_details["reason"] == "deadline_unknown"
        release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert finalizers == []
        assert not bundle.engine._cancel_settlements
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_real_control_handoff_retains_finalizer_after_deadline() -> None:
    from linktools.ai.task._service_impl import DefaultTaskGraphService

    bundle = await _Bundle.create()
    try:
        service = object.__new__(DefaultTaskGraphService)
        service._metric_projector = None
        entered = asyncio.Event()
        release = asyncio.Event()
        completed = asyncio.Event()

        async def authorize(*args, **kwargs):
            return None

        async def finalize(*args):
            entered.set()
            await release.wait()
            completed.set()

        service._authorize_graph = authorize
        service._cancel_finalizer = finalize
        bundle.graph.cancel = service.cancel
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(settle_timeout_seconds=0.02)
        assert caught.value.safe_details["reason"] == "control_pending"
        assert entered.is_set()
        release.set()
        await asyncio.wait_for(completed.wait(), 1)
        for _ in range(4):
            await asyncio.sleep(0)
        assert not bundle.engine._cancel_settlements
        assert bundle.graph.state_calls == 0
        await bundle.close()
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_budget_expired_before_scheduling_does_not_start_activation() -> None:
    bundle = await _Bundle.create()
    try:
        activated = []

        class Engine:
            async def _activate_graph(self, graph_id, principal):
                activated.append(graph_id)

        bundle.engine._activate_graph = Engine()._activate_graph
        run = bundle.graph_run
        with pytest.raises(AIError) as caught:
            await run.cancel(settle_timeout_seconds=1e-100)
        assert caught.value.safe_details["reason"] == "deadline_unknown"
        assert not activated
        assert not bundle.engine._cancel_settlements
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_cancel_requires_terminal_nodes_even_with_terminal_graph() -> None:
    from linktools.ai.task import TaskNode, TaskNodeView

    bundle = await _Bundle.create()
    try:
        node = TaskNodeView("graph", "node", (), TaskStatus.RUNNING, None, 0, None, None, None, None)

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()
            bundle.graph.result = TaskGraphState(graph_id, TaskStatus.CANCELLED, (TaskNode("node"),), (node,), 1)

        bundle.graph.cancel = cancel
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(settle_timeout_seconds=0.05)
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details["reason"] == "deadline_nonterminal"
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_cancel_cannot_claim_terminal_outcome_when_readback_fails() -> None:
    bundle = await _Bundle.create()
    try:
        async def failed_state(graph_id, *, principal):
            raise AIError(ErrorCode.STORAGE_UNAVAILABLE)

        async def cancel(graph_id, request, *, admission_guard=None):
            if admission_guard is not None:
                admission_guard()

        bundle.graph.cancel = cancel
        bundle.graph.state = failed_state
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.cancel(idempotency_key="control", settle_timeout_seconds=1)
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details["reason"] == "state_read_failed"
        assert caught.value.safe_details["cause_code"] == ErrorCode.STORAGE_UNAVAILABLE.value
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_graph_wait_reconnects_from_acknowledged_cursor_within_one_budget(monkeypatch) -> None:
    from linktools.ai.errors import ObservationError
    from linktools.ai.observe import WaitResult
    from linktools.ai.task.engine import _run

    bundle = await _Bundle.create()
    calls = []

    async def wait_for_result(**kwargs):
        calls.append((kwargs["cursor"], kwargs["timeout_seconds"]))
        if len(calls) == 1:
            raise ObservationError("stream", cursor="last-seen")
        return WaitResult(TaskGraphState("graph", TaskStatus.SUCCEEDED, (), ()), "last-seen")

    monkeypatch.setattr(_run, "wait_for_result", wait_for_result)
    try:
        outcome = await bundle.graph_run.wait(
            on_event=lambda event: asyncio.sleep(0), cursor="initial", timeout_seconds=1, raise_on_stream_error=True, stream_reconnect_attempts=1,
        )
        assert outcome.result.status is TaskStatus.SUCCEEDED
        assert [cursor for cursor, _ in calls] == ["initial", "last-seen"]
        assert 0 < calls[1][1] < calls[0][1] == 1
    finally:
        await bundle.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin,details", [
    ("callback", {}), ("stream", {"phase": "cleanup"}), ("stream", {"cleanup_pending": True}),
])
async def test_graph_wait_does_not_reconnect_an_unsettled_observer(monkeypatch, origin, details) -> None:
    from linktools.ai.errors import ObservationError
    from linktools.ai.task.engine import _run

    bundle = await _Bundle.create()
    error = ObservationError(origin, cursor="last-seen", safe_details=details)
    calls = []

    async def wait_for_result(**kwargs):
        calls.append(kwargs["cursor"])
        raise error

    monkeypatch.setattr(_run, "wait_for_result", wait_for_result)
    try:
        with pytest.raises(ObservationError) as caught:
            await bundle.graph_run.wait(raise_on_stream_error=True, stream_reconnect_attempts=3)
        assert caught.value is error and calls == [None]
    finally:
        await bundle.close()


@pytest.mark.asyncio
async def test_graph_wait_reports_unconfirmed_when_backoff_cannot_fit(monkeypatch) -> None:
    from linktools.ai.errors import ObservationError
    from linktools.ai.task.engine import _run

    bundle = await _Bundle.create()
    calls = []

    async def wait_for_result(**kwargs):
        calls.append(kwargs["timeout_seconds"])
        raise ObservationError("stream", cursor="last-seen")

    monkeypatch.setattr(_run, "wait_for_result", wait_for_result)
    try:
        with pytest.raises(AIError) as caught:
            await bundle.graph_run.wait(
                timeout_seconds=0.01, raise_on_stream_error=True, stream_reconnect_attempts=3,
            )
        assert calls == [0.01]
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details["reason"] == "wait_deadline"
    finally:
        await bundle.close()
