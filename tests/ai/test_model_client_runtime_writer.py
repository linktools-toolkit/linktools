#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Actual SDK client attempts follow existing Runtime request boundaries."""
from ._runtime_test_helpers import model_features

import asyncio
import json
import weakref
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import Principal, RunBudget, agent_run_id
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model import ModelClientRequest, ModelClientRequestRecorder
from linktools.ai.execution import Execution, ExecutionInputContext
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime._metric_capability import ModelObservationCapability
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence._staging_step_archive import StagingAgentRunStore
from linktools.ai.capability import TraceCapability

from .test_model_client_request_capture import _agents, _model, _binding, _response
from .test_model_client_response_capture import _DONE, _EVENT, _Stream, _invoke


async def _attempts(execution: Execution) -> list[tuple[ModelClientRequest, ...]]:
    items = (await execution.model_interactions(include_client_requests=True)).items
    assert all(item.client_requests_included and not item.content_included for item in items)
    assert all(item.request == {} and item.response is None for item in items)
    assert all(item.client_requests is not None for item in items)
    return [item.client_requests for item in items if item.execution_id == execution.execution_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", (False, True))
async def test_client_recorder_binds_model_dispatch_in_preexisting_task(
    monkeypatch: pytest.MonkeyPatch, streaming: bool,
) -> None:
    sent: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.content)
        return _response(request)

    model, _clients = _model(monkeypatch, handler)
    recorder = ModelClientRequestRecorder(record_http_bodies=True)
    wrapped = recorder.wrap_model(model)
    ready = asyncio.Event()

    async def consume() -> None:
        await ready.wait()
        await _invoke(wrapped, streaming)

    async with model:
        task = asyncio.create_task(consume())
        with recorder:
            ready.set()
            await task
    assert [attempt.body for attempt in recorder.requests] == sent
    assert len(sent) == 1
    assert recorder.requests[0].response is not None
    assert recorder.requests[0].response.complete


@pytest.mark.asyncio
async def test_agent_dispatch_without_a_logical_request_still_fails_integrity() -> None:
    model = TestModel()
    capability = ModelObservationCapability(
        None, source_namespace="default", tenant_id="default", execution_id="execution",
        session_id=None, agent_run_id="run", agent_id="default",
    )
    context = RunContext(deps=None, model=model, usage=RunUsage(), run_step=1)
    request = await capability.prepare_model_request(context, ModelRequestContext(
        model=model, messages=[], model_settings=None, model_request_parameters=ModelRequestParameters(),
    ))
    wrapped = capability.get_wrapper_model(request.model)
    assert wrapped is not None
    with pytest.raises(AIError) as caught:
        await wrapped.request([], None, ModelRequestParameters())
    assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_model_observation_serving_wrapper_does_not_retain_request_contexts() -> None:
    model = TestModel()
    capability = ModelObservationCapability(
        None, source_namespace="default", tenant_id="default", execution_id="execution",
        session_id=None, agent_run_id="run", agent_id="default",
    )
    context = RunContext(deps=None, model=model, usage=RunUsage(), run_step=1)
    request = await capability.prepare_model_request(context, ModelRequestContext(
        model=model, messages=[], model_settings=None, model_request_parameters=ModelRequestParameters(),
    ))
    wrapped = capability.get_wrapper_model(request.model)
    assert wrapped is not None
    context_ref, request_ref = weakref.ref(context), weakref.ref(request)
    del context, request
    assert context_ref() is None
    assert request_ref() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("budgeted", (False, True))
async def test_runtime_records_compaction_and_agent_dispatches_separately(
    monkeypatch: pytest.MonkeyPatch, budgeted: bool,
) -> None:
    sent: list[bytes] = []
    received: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.content)
        response = _response(request)
        received.append(response.content)
        return response

    # The complete history exceeds the window; its summarized prefix fits one request.
    models, _clients = _binding(monkeypatch, handler, context_window=2900)
    history = []
    for index in range(20):
        history.extend((
            ModelRequest(parts=[UserPromptPart(f"user-{index} " + "x" * (100 if index <= 10 else 520))]),
            ModelResponse(parts=[TextPart(f"answer-{index} " + "y" * (100 if index <= 10 else 520))]),
        ))
    storage = PersistenceStorage.in_memory()
    features = _agents()
    features.capability(TraceCapability(record_http_bodies=True), scope="runtime")
    async with Persistence.open('default', storage=storage) as persistence_112, Runtime.open(persistence=persistence_112, features=model_features(models, features)) as runtime:
        execution = await runtime.agents.get("default").start(
            "continue", input_context=ExecutionInputContext.from_messages(history),
            budget=RunBudget(model_requests=2) if budgeted else None,
        )
        assert (await execution.wait(timeout_seconds=10)).result.status == "SUCCEEDED"
        items = (await execution.model_interactions()).items
        assert [item.purpose for item in items] == ["compaction", "agent"]
        assert [item.model_request_seq for item in items] == [1, 2]
        if budgeted:
            usage = await execution.budget_usage()
            assert usage.model_requests == 2 and usage.in_flight_model_requests == 0
        attempts = await _attempts(execution)
        assert len(attempts) == 2 and all(len(value) == 1 for value in attempts)
        assert [value[0].body for value in attempts] == sent
        assert [value[0].response.body for value in attempts] == received
        assert all(value[0].response.complete for value in attempts)
        assert [json.loads(body).get("stream", False) for body in sent] == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("outcome", ("success", "retry", "read_error", "cancel"))
@pytest.mark.parametrize("record_http_bodies", (False, True))
async def test_runtime_flushes_original_attempts_only_at_request_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, outcome: str, record_http_bodies: bool,
) -> None:
    partial = _EVENT.replace(b'"finish_reason": "stop"', b'"finish_reason": null')
    chunks: list[bytes | BaseException] = [partial]
    if outcome == "read_error":
        chunks.append(httpx2.ReadError("fixture stream failure"))
    elif outcome != "cancel":
        chunks.append(_DONE)
    stream = _Stream(chunks, block=outcome == "cancel")
    stage = StagingAgentRunStore.stage_model_interaction

    def stage_after_stream_close(store: StagingAgentRunStore, interaction: Any) -> None:
        if interaction.status != "RUNNING":
            assert stream.closes == 1
            assert interaction.client_requests[-1].response is not None
        stage(store, interaction)

    monkeypatch.setattr(StagingAgentRunStore, "stage_model_interaction", stage_after_stream_close)
    sent: list[bytes] = []
    failure = b'{"error":{"message":"retry once"},"unknown":true}'

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.content)
        if outcome == "retry" and len(sent) == 1:
            return httpx2.Response(429, headers={"content-type": "application/json"}, content=failure)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    models, _clients = _binding(monkeypatch, handler, retries=int(outcome == "retry"))
    storage = PersistenceStorage.in_memory() if backend == "memory" else PersistenceStorage.sqlite(tmp_path / "state.db")
    features = _agents()
    features.capability(TraceCapability(record_http_bodies=record_http_bodies), scope="runtime")
    async with Persistence.open('default', storage=storage) as persistence_168, Runtime.open(persistence=persistence_168, features=model_features(models, features)) as runtime:
        execution = await runtime.agents.get("default").start("original prompt")
        if outcome == "cancel":
            await asyncio.wait_for(stream.blocked.wait(), 5)
            run_id = agent_run_id(
                namespace="default", tenant_id="default", execution_id=execution.execution_id,
                agent_run_seq=1,
            )
            staged = await runtime._run_store.list_model_interactions(agent_run_id=run_id)
            assert len(staged) == 1 and staged[0].status == "RUNNING"
            assert staged[0].client_requests is None
            archive = runtime._run_store.read_store(PersistenceDomain.TRACE)
            records = await archive.list_model_interactions(agent_run_id=run_id)
            assert all(record.client_requests is None for record in records)
            await execution.cancel()
        result = (await execution.wait(timeout_seconds=10)).result
        assert result.status == {"read_error": "FAILED", "cancel": "CANCELLED"}.get(outcome, "SUCCEEDED")
        logical_requests = await _attempts(execution)
        assert len(logical_requests) == 1
        attempts = logical_requests[0]
        assert [attempt.body for attempt in attempts] == (sent if record_http_bodies else [None] * len(sent))
        assert len(attempts) == (2 if outcome == "retry" else 1)
        if outcome == "retry":
            assert attempts[0].response.status_code == 429
            assert attempts[0].response.body == (failure if record_http_bodies else None)
        response = attempts[-1].response
        assert response is not None and response.status_code == 200
        assert response.body == (partial + (_DONE if outcome in {"success", "retry"} else b"") if record_http_bodies else None)
        assert response.complete is (record_http_bodies and outcome in {"success", "retry"})
        diagnostics = attempts[-1].diagnostics
        assert diagnostics["received_bytes"] == sum(map(len, stream.received))
        assert diagnostics["headers_received_ns"] <= diagnostics["first_chunk_ns"] <= diagnostics["last_chunk_ns"]
        assert diagnostics["close_started_ns"] <= diagnostics["close_finished_ns"]
        assert "sdk_entered_ns" in diagnostics
        if outcome in {"success", "retry"}:
            assert diagnostics["sdk_entered_ns"] <= diagnostics["sdk_exhausted_ns"]
        elif outcome == "read_error":
            assert "sdk_iteration_error_type" in diagnostics
        assert stream.closes == 1


@pytest.mark.asyncio
async def test_concurrent_subagents_keep_original_attempts_with_their_own_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, list[bytes]] = {}
    children_ready = asyncio.Event()
    child_count = 0

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal child_count
        messages = json.loads(request.content)["messages"]
        prompt = next(message["content"] for message in messages if message["role"] == "user")
        sent.setdefault(prompt, []).append(request.content)
        if prompt.startswith("child-"):
            child_count += 1
            if child_count == 2:
                children_ready.set()
            await asyncio.wait_for(children_ready.wait(), 5)
        if prompt.startswith("root-") and not any(message["role"] == "tool" for message in messages):
            delta = {"role": "assistant", "tool_calls": [{
                "index": 0, "id": "delegate-" + prompt, "type": "function",
                "function": {"name": "delegate_task", "arguments": json.dumps({
                    "id": "child", "task": prompt.replace("root-", "child-"),
                })},
            }]}
            finish = "tool_calls"
        else:
            delta = {"role": "assistant", "content": "done " + prompt}
            finish = "stop"
        body = b"data: " + json.dumps({
            "id": "chatcmpl-" + prompt, "object": "chat.completion.chunk", "created": 1,
            "model": "gpt-4o", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }).encode() + b"\n\n" + _DONE
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    models, _clients = _binding(monkeypatch, handler)
    group = RuntimeFeatures("application")
    group.capability(TraceCapability(record_http_bodies=True), scope="runtime")
    group.agent("default", model="default", allow_tools=(), allow_subagents=("child",))
    group.agent("child", model="default", allow_tools=(), allow_subagents=())
    storage = PersistenceStorage.in_memory()
    principal = Principal("owner", "default")
    async with Persistence.open('default', storage=storage) as persistence_251, Runtime.open(persistence=persistence_251, features=model_features(models, group)) as runtime:
        parents = await asyncio.gather(*(runtime.agents.get("default").start(f"root-{i}", principal=principal) for i in range(2)))
        results = await asyncio.gather(*(execution.wait(timeout_seconds=15) for execution in parents))
        assert all(value.result.status == "SUCCEEDED" for value in results)
        for index, parent in enumerate(parents):
            attempts = await _attempts(parent)
            assert [value.body for request in attempts for value in request] == sent[f"root-{index}"]
            children = await runtime.executions.list_children(parent.execution_id, principal=principal)
            assert len(children) == 1
            child = await runtime.executions.get(children[0].execution_id, principal=principal)
            attempts = await _attempts(child)
            assert [value.body for request in attempts for value in request] == sent[f"child-{index}"]
        assert child_count == 2
