#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Declared Task cleanup and external effect certainty remain separate."""

import asyncio
from pathlib import Path

import pytest

from linktools.ai.core import ExecutionStatus, JsonValue, Principal, TaskStatus
from linktools.ai.errors import ErrorCode
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.task.engine import TaskEngine
from linktools.ai.task import Task, TaskGraph, TaskNode, TaskNodeContext

from ._runtime_test_helpers import _wait_for_committed



@pytest.mark.asyncio
@pytest.mark.parametrize("effect_policy", ("none", "non_replay_safe"))
@pytest.mark.parametrize("cleanup_fails", (False, True))
async def test_declared_cancel_callback_runs_without_claiming_external_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    effect_policy: str,
    cleanup_fails: bool,
) -> None:
    monkeypatch.setenv("LINKTOOLS_PATH", str(tmp_path / "linktools"))
    started = asyncio.Event()
    stopped = asyncio.Event()
    calls: list[str] = []

    async def execute(context: TaskNodeContext[None]) -> JsonValue:
        del context
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return None

    async def cancel(context: TaskNodeContext[None]) -> None:
        assert stopped.is_set()
        calls.append(context.execution_id)
        if cleanup_fails:
            raise RuntimeError("cleanup outcome is uncertain")

    task = Task("declared-cleanup", execute, effect_policy=effect_policy, cancel=cancel)
    graph = TaskGraph("declared-cleanup", (TaskNode("node", task=task),))
    storage = PersistenceStorage.in_memory()
    async with Persistence.open('declared-cleanup', storage=storage) as persistence_52, TaskEngine.open(task, persistence=persistence_52) as engine:
        run = await engine.start(graph, principal=Principal("owner", "default"), idempotency_key="start")
        await asyncio.wait_for(started.wait(), timeout=10)
        execution = await run.execution("node")
        result = await asyncio.wait_for(
            run.cancel(idempotency_key="cancel"), timeout=10
        )
        expected = (
            TaskStatus.CANCELLED
            if effect_policy == "none" and not cleanup_fails
            else TaskStatus.RECOVERY_REQUIRED
        )
        assert result.status is expected
        assert calls == [execution.execution_id]
        view = await engine._execution_service.inspect(execution.execution_id, principal=Principal("owner", "default"))
        if expected is TaskStatus.CANCELLED:
            assert view.status is ExecutionStatus.CANCELLED
        elif not cleanup_fails:
            assert view.status is ExecutionStatus.RECOVERY_REQUIRED
            state = await run.state(include_content=True)
            assert (
                state.node_states[0].error_code
                == ErrorCode.TASK_EFFECT_UNKNOWN.value
            )
        else:
            assert view.status not in {
                ExecutionStatus.CANCELLED,
                ExecutionStatus.SUCCEEDED,
            }

        repeated = await run.cancel(idempotency_key="cancel")
        assert repeated.status is expected
        if expected is TaskStatus.RECOVERY_REQUIRED:
            recovered = await run.recover(idempotency_key="recover")
            assert recovered.status is TaskStatus.RECOVERY_REQUIRED
        assert calls == [execution.execution_id]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "node_id", "receipt_at_timeout"),
    [
        ("control_registration", None, None),
        ("node_exit", "model_node", "RUNNING"),
        ("node_cancel_callback", "model_node", "RUNNING"),
        ("runtime_cleanup", None, "RUNNING"),
        ("receipt_write", None, "RUNNING"),
        ("metric_projection", None, "SUCCEEDED"),
        ("scheduler_metrics", None, "SUCCEEDED"),
    ],
)
async def test_cancel_deadline_logs_actual_stage_without_changing_settlement(
    tmp_path, monkeypatch, caplog, stage, node_id, receipt_at_timeout,
) -> None:
    from time import monotonic

    from pydantic_ai import Agent, NativeOutput
    from pydantic_ai.exceptions import OutputTokenLimitExceeded
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits

    from linktools.ai.errors import AIError
    from linktools.ai.runtime._agent_executor import _execution_error
    from linktools.ai.task import TaskMetricProjector
    from linktools.ai.task.engine import _run as run_module

    started = asyncio.Event()
    stalled = asyncio.Event()
    release = asyncio.Event()

    async def gate() -> None:
        stalled.set()
        await release.wait()

    async def execute(context: TaskNodeContext[None]) -> JsonValue:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            if stage == "node_exit":
                await gate()
        return None

    async def cancel(context: TaskNodeContext[None]) -> None:
        if stage == "node_cancel_callback":
            await gate()

    graph_id = "cancel-diagnostics-graph"
    key = graph_id + ":timeout-cancel"
    task = Task("cancel-timeout-diagnostics", execute, effect_policy="none", cancel=cancel)
    tasks = (task,)
    nodes = (TaskNode("model_node", task=task),)
    slow_metrics = stage in {"metric_projection", "scheduler_metrics"}
    if slow_metrics:
        async def model_reaches_cap(context: TaskNodeContext[None]) -> JsonValue:
            model = FunctionModel(lambda *_: ModelResponse(
                parts=[TextPart('{"result":')],
                finish_reason="length",
                usage=RequestUsage(output_tokens=32_768),
            ))
            try:
                await Agent(model, model_settings={"max_tokens": 32_768}, output_type=NativeOutput(dict)).run("test")
            except OutputTokenLimitExceeded as error:
                mapped = _execution_error(error, usage_limits=UsageLimits(), run_usage=RunUsage())
                assert mapped.code is ErrorCode.MODEL_RESPONSE_INVALID
                raise mapped from error
            raise AssertionError("incomplete provider output did not fail")

        model_task = Task("cancel-diagnostics-model-cap", model_reaches_cap, effect_policy="none")
        tasks = (task, model_task)
        nodes = (TaskNode("model_node", task=model_task), TaskNode("pending", task=task))
    graph = TaskGraph(graph_id, nodes)
    principal = Principal("owner", "default")
    storage = PersistenceStorage.from_root(tmp_path / "state", exclusive_writer=True)
    async with Persistence.open("cancel-diagnostics", storage=storage) as persistence, TaskEngine.open(
        *tasks, persistence=persistence,
    ) as engine:
        run = await engine.start(graph, principal=principal, idempotency_key="start")
        await asyncio.wait_for(started.wait(), timeout=10)
        if slow_metrics:
            async def read_model_node():
                return next(node for node in (await run.state()).node_states if node.node_id == "model_node")

            model_node = await _wait_for_committed(
                read_model_node, lambda node: node.status is TaskStatus.FAILED, timeout=10,
            )
            with pytest.raises(AIError) as wait_error:
                await run.wait(timeout_seconds=0.5)
            assert wait_error.value.code is ErrorCode.WAIT_TIMEOUT
            assert model_node.error_code == ErrorCode.MODEL_RESPONSE_INVALID.value
        service = engine._graph_service
        if stage == "control_registration":
            original = service._claim_cancel_operation

            async def claim(*args, **kwargs):
                await gate()
                return await original(*args, **kwargs)

            monkeypatch.setattr(service, "_claim_cancel_operation", claim)
        elif stage == "runtime_cleanup":
            cleanup = service._cleanup_graph_runtime

            async def clean(*args, **kwargs):
                await gate()
                return await cleanup(*args, **kwargs)

            monkeypatch.setattr(service, "_cleanup_graph_runtime", clean)
        elif stage == "receipt_write":
            record_success = service._record_success

            async def write_receipt(*args, **kwargs):
                await gate()
                return await record_success(*args, **kwargs)

            monkeypatch.setattr(service, "_record_success", write_receipt)
        elif slow_metrics:
            # This is the same model-cap/slow-recorder scenario that previously
            # used up the entire cancellation deadline after settlement.
            recorded = []

            class Recorder:
                async def try_record(self, observation) -> bool:
                    await gate()
                    recorded.append(observation)
                    return True

            projector = TaskMetricProjector(
                persistence.task.tasks, Recorder(), source_namespace="cancel-diagnostics",
                admissions=persistence.task.admissions,
            )
            monkeypatch.setattr(service, "_metric_projector", projector)
            if stage == "scheduler_metrics":
                # Scheduler termination can also share the projector with cancellation.
                monkeypatch.setattr(engine._launcher, "_metric_projector", projector)
            closing = None
            try:
                t0 = monotonic()
                result = await run.cancel(idempotency_key=key, settle_timeout_seconds=4)
                assert monotonic() - t0 < 4
                assert result.status is TaskStatus.FAILED
                receipt = await persistence.task.operations.get(key, tenant_id=principal.tenant_id)
                assert receipt.status.name == receipt_at_timeout and receipt.result_ref == graph_id
                settled = await run.state()
                assert {node.node_id: node.status for node in settled.node_states} == {
                    "model_node": TaskStatus.FAILED, "pending": TaskStatus.CANCELLED,
                }
                await asyncio.wait_for(stalled.wait(), timeout=3)
                closing = asyncio.create_task(engine.close())
                # The sink remains stalled beyond the old 4 s cancel deadline.
                done, _ = await asyncio.wait({closing}, timeout=4.05)
                assert not done and not recorded
                assert not [r for r in caplog.records if "task graph cancel timed out:" in r.message]
            finally:
                release.set()
                if closing is not None:
                    await asyncio.wait_for(asyncio.shield(closing), timeout=10)
            assert len(recorded) == 3  # one graph and two node-attempt observations
            return

        class PhaseDeadline:
            def __getattr__(self, name):
                return getattr(asyncio, name)

            async def wait(self, tasks, *, timeout):
                # This exercises the diagnostic at the blocked phase. Tests for the
                # caller's total deadline live in test_task_cancel_settlement.py.
                await asyncio.wait_for(stalled.wait(), timeout=timeout)
                return await asyncio.wait(tasks, timeout=1)

        try:
            with monkeypatch.context() as scoped, pytest.raises(AIError) as caught:
                scoped.setattr(run_module, "asyncio", PhaseDeadline())
                await run.cancel(idempotency_key=key, settle_timeout_seconds=15)
            assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
            assert caught.value.safe_details["reason"] == "control_pending"
            assert caught.value.safe_details["cleanup_pending"] is True
            assert stalled.is_set()
            warnings = [r for r in caplog.records if "task graph cancel timed out:" in r.message]
            (warning,) = warnings
            assert warning.levelname == "WARNING"
            assert f"graph_id={graph_id!r} node_id={node_id!r} step={stage}" in warning.message
            assert key not in warning.message
            elapsed_ms, step_ms, stages_ms = warning.args[3:]
            assert elapsed_ms >= 900
            assert step_ms >= 0
            assert stage in stages_ms and "activation" in stages_ms
            assert abs(sum(stages_ms.values()) - elapsed_ms) < 2

            receipt = await persistence.task.operations.get(key, tenant_id=principal.tenant_id)
            assert (receipt.status.name if receipt else None) == receipt_at_timeout
        finally:
            release.set()

        (settlement,) = engine._cancel_settlements
        await asyncio.wait_for(asyncio.shield(settlement.task), timeout=10)
        settled = await run.state()
        assert settled.status is TaskStatus.CANCELLED
        assert {node.node_id: node.status for node in settled.node_states} == {"model_node": TaskStatus.CANCELLED}
        committed = await persistence.task.operations.get(key, tenant_id=principal.tenant_id)
        assert committed.status.name == "SUCCEEDED"
        assert committed.result_ref == graph_id
        assert not engine._cancel_settlements
