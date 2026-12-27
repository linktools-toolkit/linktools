#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent completion telemetry must not race its cleaned execution outcome."""

import asyncio
import json
import multiprocessing
import signal
from dataclasses import replace

import httpx2
import pytest
from pydantic_ai_harness.step_persistence import StepPersistence
from pydantic_ai.capabilities import AbstractCapability
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.capability import AgentContext, TraceCapability
from linktools.ai.core import ExecutionStatus
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.migrate import provision_database
from linktools.ai.model import _openai, create_model_binding
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.observe import Metrics
from linktools.ai.observe._memory import InMemoryMetricStore
from linktools.ai.observe.service import MetricsService
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from .test_model_stream_retry import _Source, _event
from .test_official_runtime_recovery import _RecoverySessionPolicy


class _Answer(BaseModel):
    value: int


class _NormalizeAfterRun(AbstractCapability):
    async def wrap_run(self, ctx, *, handler):
        result = await handler()
        return replace(result, output={"value": result.output["value"] + 2})


class _BlockingAgentMetricStore(InMemoryMetricStore):
    def __init__(self, entered):
        super().__init__()
        self.entered = entered

    async def put_observations(self, namespace, observations):
        if any(item.kind == "linktools.agent.run" and item.status == "SUCCEEDED" for item in observations):
            self.entered.set()
            await asyncio.Event().wait()
        await super().put_observations(namespace, observations)


async def _worker(pipe, db, *, owner):
    metric_entered = asyncio.Event()
    execution_committed = asyncio.Event()
    task_result_ready = asyncio.Event()
    calls = 0

    async def work(_ctx: AgentContext[None]) -> str:
        pipe.send(("effect", "saved"))
        return "existing receipt"

    async def gateway(request):
        nonlocal calls
        calls += 1
        pipe.send(("provider", calls))
        assert owner and calls <= 2, "a recovered terminal result must not call the model"
        body = json.loads(await request.aread())
        name = "work" if calls == 1 else next(
            tool["function"]["name"] for tool in body["tools"] if tool["function"]["name"] != "work"
        )
        answer = {} if calls == 1 else {"value": 7}
        call = {"index": 0, "id": f"call-{calls}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(answer)}}
        usage = {"prompt_tokens": 10 + calls, "completion_tokens": 20 + calls, "total_tokens": 30 + 2 * calls}
        assert body.get("stream")
        payload = {"id": "fixture", "object": "chat.completion.chunk", "created": 1,
                   "model": "fixture", "choices": [], "usage": usage}
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=_Source([
            _event({"tool_calls": [call]}, finish="tool_calls"),
            b"data: " + json.dumps(payload).encode() + b"\n\n", b"data: [DONE]\n\n",
        ]))

    engine = create_async_engine(f"sqlite+aiosqlite:///{db}")
    namespace = "graph-native-terminal"
    policy = _RecoverySessionPolicy()
    try:
        if owner:
            async with engine.connect() as conn:
                assert (await conn.exec_driver_sql("PRAGMA journal_mode=WAL")).scalar_one() == "wal"
            await provision_database(engine)
        steps = SqlStepStore(engine, namespace=namespace, tenant_id="default")
        await steps.initialize()
        features = RuntimeFeatures(namespace, defaults={"execution": {"retain_history": True}})
        features.capability(StepPersistence(store=steps, capture_frontier=True), scope="runtime")
        features.capability(TraceCapability(), scope="runtime")
        features.capability(_NormalizeAfterRun(), id="normalize", scope="runtime")
        features.tool(work, effect_policy="non_replay_safe")
        features.model("default", create_model_binding(
            api="openai", model="fixture", base_url="https://offline.invalid/v1", api_key="fake", max_retries=0,
        ))
        features.agent("default", model="default", allow_tools=("work",))
        with pytest.MonkeyPatch.context() as patches:
            patches.setattr(_openai, "DefaultAsyncHttpxClient", lambda **kwargs:
                            httpx2.AsyncClient(transport=httpx2.MockTransport(gateway), **kwargs))
            async with Persistence.open(namespace, storage=PersistenceStorage.sql(engine)) as state, Runtime.open(
                persistence=state, authorization=policy, features=features,
                metrics=Metrics.from_store(_BlockingAgentMetricStore(metric_entered)) if owner else None,
            ) as runtime:
                principal = runtime.default_principal
                backend = runtime._execution_service.runtime_backend()
                if owner:
                    commit = backend.terminal_outcomes.commit_success
                    schedule = MetricsService.schedule

                    async def observe_commit(*args, **kwargs):
                        result = await commit(*args, **kwargs)
                        assert result.status is ExecutionStatus.SUCCEEDED
                        execution_committed.set()
                        return result

                    async def pause_task_result(*args, **kwargs):
                        task_result_ready.set()
                        await asyncio.Event().wait()

                    def observe_schedule(service, observation):
                        if observation.kind == "linktools.agent.run" and observation.status == "SUCCEEDED":
                            pipe.send(("metric_after_commit", execution_committed.is_set()))
                        return schedule(service, observation)

                    patches.setattr(backend.terminal_outcomes, "commit_success", observe_commit)
                    patches.setattr(MetricsService, "schedule", observe_schedule)
                    patches.setattr(state.task.tasks, "complete", pause_task_result)

                async with TaskEngine.open(persistence=state, context=runtime.context, authorization=policy) as tasks:
                    task = Task.from_agent("test.agent", runtime.agents.get())
                    graph = tasks.with_definitions(task)
                    if owner:
                        run = await graph.start(TaskGraph("graph", (
                            TaskNode("audit", task=task, input=AgentTaskInput("use work and answer"), output_type=_Answer),
                        )), idempotency_key="start", principal=principal)
                        await asyncio.wait_for(asyncio.gather(metric_entered.wait(), task_result_ready.wait()), 15)
                    else:
                        run = await graph.get("graph", principal=principal)
                    execution_id = (await run.execution("audit")).execution_id
                    current = await backend.load_execution(execution_id, tenant_id=principal.tenant_id)
                    assert current.status is ExecutionStatus.SUCCEEDED
                    assert current.result.output.decode() == {"value": 9}
                    tool_receipts = await state.checkpoint.tools.list_by_execution(execution_id, tenant_id=principal.tenant_id)
                    assert len(tool_receipts) == 1
                    if owner:
                        pipe.send(("barrier", execution_id))
                        await asyncio.Event().wait()
                    else:
                        for _ in range(2):
                            await run.recover(idempotency_key="recover")
                            assert (await run.wait(timeout_seconds=15)).result.status.value == "SUCCEEDED"
                        output = await run.results(include_content=True)
                        assert output.items[0].output == {"value": 9}
                        final = await backend.load_execution(execution_id, tenant_id=principal.tenant_id)
                        assert final.producer_generation == current.producer_generation
                        assert final.agent_run_seq == current.agent_run_seq == 1
                        usage = final.result.usage
                        assert (usage.model_requests, usage.tool_calls, usage.input_tokens, usage.output_tokens) == (2, 1, 23, 43)
                        assert await state.checkpoint.tools.list_by_execution(execution_id, tenant_id=principal.tenant_id) == tool_receipts
                        pipe.send(("result", execution_id))
    finally:
        await engine.dispose()


def _process(pipe, db, owner):
    try:
        asyncio.run(_worker(pipe, db, owner=owner))
    except BaseException:
        import traceback
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        pipe.close()


def test_closed_graph_execution_is_recoverable_before_agent_metrics_complete(tmp_path):
    context = multiprocessing.get_context("spawn")
    db = tmp_path / "state.db"
    events = []

    def run(owner):
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=_process, args=(child, db, owner))
        process.start()
        child.close()
        target = "barrier" if owner else "result"
        try:
            while parent.poll(30):
                kind, payload = parent.recv()
                if kind == "error":
                    pytest.fail(payload)
                if kind == target:
                    if owner:
                        process.kill()
                    process.join(20)
                    assert process.exitcode == (-signal.SIGKILL if owner else 0)
                    return payload
                events.append((kind, payload))
            pytest.fail(f"did not reach {target}: {events}")
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)
            parent.close()

    assert run(True) == run(False)
    assert events == [("provider", 1), ("effect", "saved"), ("provider", 2), ("metric_after_commit", True)]
