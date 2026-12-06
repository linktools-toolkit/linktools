#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A durable corrective model request is only sent once across a process exit."""
import asyncio
import json
import multiprocessing
import signal
from contextlib import asynccontextmanager
from dataclasses import replace
from sqlalchemy.ext.asyncio import create_async_engine
import httpx2

import pytest

from linktools.ai.capability import AgentContext
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from pydantic import BaseModel
from pydantic_ai.capabilities import AbstractCapability
from .test_official_runtime_recovery import _RecoverySessionPolicy

from linktools.ai.capability import TraceCapability
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.model import create_model_binding, _openai
from .test_model_stream_retry import _event, _Source
from linktools.ai.runtime._metric_capability import ModelObservationCapability


class Answer(BaseModel):
    value: int


class _FinalizeAnswer(AbstractCapability):
    async def wrap_run(self, ctx, *, handler):
        result = await handler()
        return replace(result, output={"value": result.output["value"] + 2})


@asynccontextmanager
async def _http_runtime(db, binding, tool, policy, *, custom_finalization,
                        model_output_retries=None, output_retries=None,
                        retry_prompts=None, output_capability=None):
    engine = create_async_engine(f"sqlite+aiosqlite:///{db}")
    async with engine.connect() as connection:
        mode = (await connection.exec_driver_sql("PRAGMA journal_mode=WAL")).scalar_one()
        assert mode == "wal"
    await provision_database(engine)
    execution_defaults = {"retain_history": True, "checkpoints": True}
    if model_output_retries is not None:
        execution_defaults["model_output_retries"] = model_output_retries
    if retry_prompts is not None:
        execution_defaults["model_output_retry_prompts"] = retry_prompts
    group = RuntimeFeatures("graph-cutoff", defaults={"execution": execution_defaults})
    group.capability(TraceCapability(), scope="runtime")
    if custom_finalization:
        group.capability(_FinalizeAnswer(), id="finalize", scope="runtime")
    if output_capability is not None:
        group.capability(output_capability, id="output-validation", scope="runtime")
    group.tool(tool, effect_policy="non_replay_safe")
    group.model("default", binding)
    group.agent("default", model="default", allow_tools=(tool.__name__,), output_retries=output_retries)
    try:
        async with Persistence.open("graph-cutoff", storage=PersistenceStorage.sql(engine)) as persistence:
            async with Runtime.open(persistence=persistence, authorization=policy, features=group) as runtime:
                yield runtime, persistence
    finally:
        await engine.dispose()


async def _worker(channel, db, boundary, owner, count):
    custom_finalization = boundary == "before_boundary_with_finalization"
    multiple_corrections = boundary == "before_second_correction"
    before_boundary = owner and (boundary == "before_boundary" or custom_finalization or multiple_corrections)
    pause_after = 3 if multiple_corrections else 2
    before_send = owner and boundary == "boundary_persisted"
    uninterrupted = boundary in {"second_cutoff", "repeat_call"}
    sent = []
    intercepted = asyncio.Event()
    monkeypatch = pytest.MonkeyPatch()
    publish = ModelObservationCapability._publish_request_event

    async def pause(self, fact, *, phase, **kwargs):
        if before_boundary and len(sent) == pause_after and phase == "started" and not intercepted.is_set():
            intercepted.set()
            await asyncio.Event().wait()
        return await publish(self, fact, phase=phase, **kwargs)

    monkeypatch.setattr(ModelObservationCapability, "_publish_request_event", pause)

    if before_send:
        original_init = ModelObservationCapability.__init__

        def init(self, *args, **kwargs):
            boundary = kwargs["model_boundary"]

            async def stop_after_checkpoint(model):
                result = await boundary(model)
                if len(sent) == 2 and not intercepted.is_set():
                    intercepted.set()
                    await asyncio.Event().wait()
                return result

            original_init(self, *args, **{**kwargs, "model_boundary": stop_after_checkpoint})

        monkeypatch.setattr(ModelObservationCapability, "__init__", init)

    async def work(_ctx: AgentContext[None]) -> str:
        channel.send(("effect", "saved"))
        return "receipt"

    async def gateway(request):
        body = json.loads(await request.aread())
        sent.append(body)
        number = count + len(sent)
        channel.send(("http", number))
        if owner and number == 3 and boundary == "accepted":
            intercepted.set()
            await asyncio.Event().wait()
        if number == 1:
            value = {"tool_calls": [{"id": "one-effect", "type": "function", "function": {
                "name": "work", "arguments": "{}"}}]}
            finish = "tool_calls"
        elif (number == 2 or (number == 3 and boundary == "second_cutoff")
              or (multiple_corrections and number in (3, 4))):
            value, finish = {"content": '{"value":'}, "length"
        else:
            assert all(t["function"]["name"] != "work" for t in body["tools"])
            tool, = [t["function"]["name"] for t in body["tools"]]
            if boundary == "repeat_call":
                tool = "work"
            value = {"tool_calls": [{"id": "answer", "type": "function", "function": {
                "name": tool, "arguments": '{"value":7}'}}]}
            finish = "tool_calls"
        if body.get("stream"):
            if "tool_calls" in value:
                value["tool_calls"][0]["index"] = 0
            final = _event(value, finish=finish)
            completion = 32768 if number == 2 else 3
            usage = b"data: " + json.dumps({"id": "synthetic", "object": "chat.completion.chunk",
                "created": 1, "model": "fixture", "choices": [], "usage": {"prompt_tokens": 2,
                "completion_tokens": completion, "total_tokens": 2 + completion}}).encode() + b"\n\n"
            return httpx2.Response(200, headers={"content-type":"text/event-stream"},
                                   stream=_Source([final, usage, b"data: [DONE]\n\n"]))
        return httpx2.Response(200, json={"id":"synthetic", "object":"chat.completion", "created":1,
            "model":"fixture","choices":[{"index":0,"message":{"role":"assistant",**value},"finish_reason":finish}],
            "usage":{"prompt_tokens":2,"completion_tokens":32768 if number == 2 else 3,
                     "total_tokens":32770 if number == 2 else 5}})

    monkeypatch.setattr(_openai, "DefaultAsyncHttpxClient", lambda **kw:
        httpx2.AsyncClient(transport=httpx2.MockTransport(gateway), **kw))
    def binding():
        return create_model_binding(api="openai", model="fixture", base_url="https://offline.invalid/v1",
                                    api_key="fake", max_retries=0)

    policy = _RecoverySessionPolicy()
    # Disable new corrections after restart; an already dispatched request must still be fenced.
    retries = 2 if multiple_corrections else (0 if not owner and boundary == "accepted" else None)
    async with _http_runtime(db, binding(), work, policy, custom_finalization=custom_finalization,
                             model_output_retries=retries) as (runtime, state):
        principal = runtime.default_principal
        async with TaskEngine.open(persistence=state, context=runtime.context, authorization=policy) as engine:
            task = Task.from_agent("probe.agent", runtime.agents.get())
            graph_engine = engine.with_definitions(task)
            if owner:
                run = await graph_engine.start(TaskGraph("graph-cutoff", (
                    TaskNode("audit", task=task, input=AgentTaskInput("use work and answer"), output_type=Answer),
                )), idempotency_key="one", principal=principal)
                if not uninterrupted:
                    await asyncio.wait_for(intercepted.wait(), 15)
            else:
                run = await graph_engine.get("graph-cutoff", principal=principal)
                await run.recover(idempotency_key="crash-recovery")
            if not owner or uninterrupted:
                result = (await run.wait(timeout_seconds=15)).result
            ident = (await run.execution("audit")).execution_id
            receipts = await state.checkpoint.tools.list_by_execution(ident, tenant_id=principal.tenant_id)
            assert len(receipts) == 1
            if owner and not uninterrupted:
                channel.send(("barrier", (ident, repr(receipts))))
                await asyncio.Event().wait()
            else:
                if custom_finalization:
                    output = await run.results(include_content=True)
                    assert output.items[0].output == {"value": 9}
                error = (await run.state()).node_states[0].error_code
                channel.send(("result", (ident, repr(receipts), result.status.value, error)))


def _process(channel, db, boundary, owner, count):
    try:
        asyncio.run(_worker(channel, db, boundary, owner, count))
    except BaseException:
        import traceback
        channel.send(("error", traceback.format_exc()))
        raise
    finally:
        channel.close()


@pytest.mark.parametrize("boundary", [
    "before_boundary", "before_boundary_with_finalization", "boundary_persisted", "accepted",
    "before_second_correction",
])
def test_graph_correction_survives_real_process_exit(tmp_path, boundary):
    context = multiprocessing.get_context("spawn")
    db = tmp_path / "runtime.db"
    seen = []
    children = []

    def run(owner, count):
        channel, child = context.Pipe()
        process = context.Process(target=_process, args=(child, db, boundary, owner, count))
        process.start()
        children.append((process, channel))
        child.close()
        target = "barrier" if owner else "result"
        while channel.poll(30):
            kind, payload = channel.recv()
            assert kind != "error", payload
            if kind == target:
                if owner:
                    process.kill()
                process.join(20)
                assert process.exitcode == (-signal.SIGKILL if owner else 0)
                return payload
            seen.append((kind, payload))
        pytest.fail(f"Did not reach {target}: {seen}")

    try:
        ident, receipts = run(True, 0)
        owner_requests = sum(k == "http" for k, _ in seen)
        assert owner_requests == (3 if boundary in {"accepted", "before_second_correction"} else 2)
        assert (tmp_path / "runtime.db-wal").exists()
        recovered_ident, recovered_receipts, status, error = run(False, owner_requests)
        assert recovered_ident == ident
        assert recovered_receipts == receipts
        assert [v for k, v in seen if k == "effect"] == ["saved"]
        requests = {"boundary_persisted": 2, "before_second_correction": 4}.get(boundary, 3)
        assert [v for k, v in seen if k == "http"] == list(range(1, requests + 1))
        may_correct = boundary.startswith("before_boundary")
        assert status == ("SUCCEEDED" if may_correct else "FAILED")
        assert error == (None if may_correct else "MODEL_RESPONSE_INVALID")
    finally:
        for process, channel in children:
            if process.is_alive():
                process.kill()
                process.join(10)
            channel.close()



@pytest.mark.parametrize("failure", ["second_cutoff", "repeat_call"])
def test_correction_does_not_send_again_or_execute_tools(tmp_path, failure):
    context = multiprocessing.get_context("spawn")
    channel, child = context.Pipe()
    process = context.Process(
        target=_process, args=(child, tmp_path / "runtime.db", failure, True, 0),
    )
    process.start()
    child.close()
    seen = []
    try:
        while channel.poll(30):
            kind, payload = channel.recv()
            assert kind != "error", payload
            if kind == "result":
                _, _, status, error = payload
                assert status == "FAILED" and error == "MODEL_RESPONSE_INVALID"
                assert [value for kind, value in seen if kind == "http"] == [1, 2, 3]
                assert [value for kind, value in seen if kind == "effect"] == ["saved"]
                process.join(20)
                assert process.exitcode == 0
                return
            seen.append((kind, payload))
        pytest.fail(f"Did not reach terminal state: {seen}")
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
        channel.close()
