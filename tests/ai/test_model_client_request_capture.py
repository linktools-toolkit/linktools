#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Original client requests remain separate from SDK message projections."""
from ._runtime_test_helpers import model_features
from linktools.ai.model import create_model_binding

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from types import TracebackType

import httpx2
import pytest
from openai import DefaultAsyncHttpxClient
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    InstructionPart, ModelMessage, ModelRequest, ModelResponse, SystemPromptPart, TextPart,
    ToolCallPart, ToolReturnPart, UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import ExecutionStatus, JsonValue, PromptLimits, agent_run_id
from linktools.ai.errors import AIError, ErrorCode

from linktools.ai.model import ModelBinding, ModelClientRequestRecorder
from linktools.ai.model import _http, _openai
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime._compaction import CompactionCapability
from linktools.ai.observe.journal import ModelRequestJournal
from linktools.ai.persistence import PersistenceDomain


from linktools.ai.capability import TRACE_RUNS, AgentServices, TraceCapability, TraceRun


class _ObservedHttpClient(DefaultAsyncHttpxClient):
    close_calls = 0

    async def aclose(self) -> None:
        self.close_calls += 1
        await super().aclose()


def _binding(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[..., object],
    *,
    retries: int = 0,
    context_window: int | None = None,
) -> tuple[ModelBinding, list[_ObservedHttpClient]]:
    clients: list[_ObservedHttpClient] = []

    def create_client(**kwargs: object) -> httpx2.AsyncClient:
        client = _ObservedHttpClient(
            transport=httpx2.MockTransport(handler), **kwargs,
        )
        clients.append(client)
        return client

    monkeypatch.setattr(_openai, "DefaultAsyncHttpxClient", create_client)
    registry = create_model_binding(api='openai',
        model="gpt-4o", base_url="https://capture.invalid/v1",
        api_key="connection-secret-never-captured", max_retries=retries,
        retry_delay=0, profile={"context_window": context_window} if context_window is not None else None,
    )
    return registry, clients


def _model(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[..., object], *, retries: int = 0,
) -> tuple[Model, list[_ObservedHttpClient]]:
    registry, clients = _binding(monkeypatch, handler, retries=retries)
    return registry.materialize(), clients


def _response(request: httpx2.Request) -> httpx2.Response:
    body = {
        "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
        "model": "gpt-4o",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"},
                     "finish_reason": "stop"}],
    }
    if not json.loads(request.content).get("stream"):
        return httpx2.Response(200, json=body)
    chunk = {
        "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1,
        "model": "gpt-4o", "choices": [{"index": 0,
            "delta": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
    }
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"},
        text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
    )


async def _request(model: Model, content: str) -> None:
    await model.request(
        [ModelRequest(parts=[UserPromptPart(content)])], None, ModelRequestParameters(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", (False, True))
async def test_model_client_request_capture_matches_dispatch_and_retains_retries(
    monkeypatch: pytest.MonkeyPatch, streaming: bool,
) -> None:
    dispatched: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        dispatched.append(request.content)
        if len(dispatched) == 1:
            return httpx2.Response(429, json={"error": {"message": "retry"}})
        return _response(request)

    model, clients = _model(monkeypatch, handler, retries=1)
    messages = [
        ModelRequest(parts=[SystemPromptPart("system"), UserPromptPart("原始\nmessage")]),
        ModelResponse(parts=[ToolCallPart("lookup", '{"value": 1}', tool_call_id="call_1")]),
        ModelRequest(parts=[ToolReturnPart("lookup", "result\ntext", tool_call_id="call_1")]),
    ]
    parameters = ModelRequestParameters(instruction_parts=[InstructionPart("instruction")])
    settings = {"extra_body": {"metadata": {"after_mapping": True}}}
    async with model:
        with ModelClientRequestRecorder(record_http_bodies=True) as capture:
            if streaming:
                async with model.request_stream(messages, settings, parameters) as response:
                    async for _event in response:
                        pass
            else:
                await model.request(messages, settings, parameters)
        assert not clients[0].is_closed
    assert len(clients) == 1 and clients[0].is_closed
    assert tuple(item.body for item in capture.requests) == tuple(dispatched)
    assert len(capture.requests) == 2
    assert all(item.api == "openai" and item.capture_error is None for item in capture.requests)
    body = json.loads(capture.requests[0].body)
    assert body["metadata"] == {"after_mapping": True}
    # Raw capture must match dispatch above; SDK JSON whitespace is not semantic.
    function = body["messages"][3]["tool_calls"][0]["function"]
    assert isinstance(function["arguments"], str)
    function["arguments"] = json.loads(function["arguments"])
    assert body["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "system", "content": "instruction"},
        {"role": "user", "content": "原始\nmessage"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1",
            "type": "function", "function": {"name": "lookup", "arguments": {"value": 1}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result\ntext"},
    ]
    assert all(b"connection-secret" not in item.body for item in capture.requests)
    assert "capture.invalid" not in repr(capture.requests)


@pytest.mark.asyncio
async def test_model_client_request_capture_separates_nested_and_concurrent_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _clients = _model(monkeypatch, _response)

    async def child(label: str) -> ModelClientRequestRecorder:
        with ModelClientRequestRecorder(record_http_bodies=True) as captured:
            await asyncio.sleep(0)
            await _request(model, label)
        return captured

    async with model:
        with ModelClientRequestRecorder(record_http_bodies=True) as outer:
            await _request(model, "before")
            with ModelClientRequestRecorder(record_http_bodies=True) as inner:
                await _request(model, "inner")
            children = await asyncio.gather(child("one"), child("two"))
            await asyncio.create_task(_request(model, "sdk-child-task"))
            await _request(model, "after")

    def prompts(capture: ModelClientRequestRecorder) -> list[str]:
        return [json.loads(item.body)["messages"][0]["content"] for item in capture.requests]

    assert prompts(outer) == ["before", "sdk-child-task", "after"]
    assert prompts(inner) == ["inner"]
    assert [prompts(item) for item in children] == [["one"], ["two"]]


@pytest.mark.asyncio
async def test_model_client_request_capture_does_not_collect_after_scope_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _clients = _model(monkeypatch, _response)
    gate = asyncio.Event()

    async def delayed() -> None:
        await gate.wait()
        await _request(model, "late")

    async with model:
        with ModelClientRequestRecorder(record_http_bodies=True) as capture:
            task = asyncio.create_task(delayed())
        gate.set()
        await task
    assert capture.requests == ()


@pytest.mark.asyncio
async def test_model_client_request_capture_keeps_provider_failure_and_cancelled_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched = asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if json.loads(request.content)["messages"][0]["content"] == "failure":
            return httpx2.Response(400, json={"error": {"message": "invalid"}})
        dispatched.set()
        await asyncio.Event().wait()
        raise AssertionError("cancelled dispatch must not complete")

    model, clients = _model(monkeypatch, handler)
    cancelled = ModelClientRequestRecorder(record_http_bodies=True)

    async def cancelled_request() -> None:
        with cancelled:
            await _request(model, "cancel")

    async with model:
        with ModelClientRequestRecorder(record_http_bodies=True) as failed:
            with pytest.raises(ModelHTTPError) as raised:
                await _request(model, "failure")
        assert raised.value.status_code == 400
        task = asyncio.create_task(cancelled_request())
        await dispatched.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(failed.requests) == len(cancelled.requests) == 1
    assert json.loads(cancelled.requests[0].body)["messages"][0]["content"] == "cancel"
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_model_client_request_capture_reports_unavailable_body_without_consuming_it() -> None:
    consumed = False

    async def content() -> AsyncIterator[bytes]:
        nonlocal consumed
        consumed = True
        yield b"body"

    request = httpx2.Request("POST", "https://capture.invalid/chat/completions", content=content())
    with ModelClientRequestRecorder(record_http_bodies=True) as capture:
        await _http.capture_request(request)
    assert not consumed
    assert len(capture.requests) == 1
    assert capture.requests[0].body is None
    assert capture.requests[0].capture_error == "body_unavailable"


@pytest.mark.asyncio
async def test_model_client_request_capture_client_lifecycle_follows_nested_agent_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, clients = _model(monkeypatch, _response)
    agent = Agent(model)
    async with model:
        async with model:
            with ModelClientRequestRecorder(record_http_bodies=True) as first:
                await agent.run("one")
            assert len(clients) == 1 and not clients[0].is_closed
        assert not clients[0].is_closed
        with ModelClientRequestRecorder(record_http_bodies=True) as second:
            await agent.run("two")
    assert len(first.requests) == len(second.requests) == 1
    assert len(clients) == 1 and clients[0].is_closed
    async with agent:
        with ModelClientRequestRecorder(record_http_bodies=True) as reopened:
            await agent.run("three")
    assert len(reopened.requests) == 1
    assert len(clients) == 2 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_model_client_request_capture_rejects_message_owner_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_request(request: httpx2.Request) -> httpx2.Response:
        pytest.fail("conflicting request must not reach the transport")

    model, _clients = _model(monkeypatch, unexpected_request)
    original = [{"role": "developer", "content": [{"type": "text", "text": "actual"}]}]
    async with model:
        with ModelClientRequestRecorder(record_http_bodies=True) as recorder:
            with pytest.raises(AIError, match="messages"):
                await model.request(
                    [ModelRequest(parts=[UserPromptPart("before-extra-body")])],
                    {"extra_body": {"messages": original}}, ModelRequestParameters(),
                )
    assert recorder.requests == ()


@pytest.mark.asyncio
async def test_model_client_request_capture_does_not_close_another_active_model_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    both_dispatched = asyncio.Event()
    release_second = asyncio.Event()
    prompts: list[str] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        label = json.loads(request.content)["messages"][0]["content"]
        prompts.append(label)
        if len(prompts) == 2:
            both_dispatched.set()
        await both_dispatched.wait()
        if label == "two":
            await release_second.wait()
        return _response(request)

    model, clients = _model(monkeypatch, handler)

    async def run(label: str) -> None:
        async with model:
            await _request(model, label)

    first = asyncio.create_task(run("one"))
    second = asyncio.create_task(run("two"))
    try:
        await asyncio.wait_for(first, 5)
        assert len(clients) == 1 and not clients[0].is_closed
    finally:
        release_second.set()
        await asyncio.wait_for(second, 5)
    assert clients[0].is_closed


class _ModelBinding:
    route_id = "default"
    provider = "test"
    model_identity = "test:test"
    contract: dict[str, JsonValue] = {"provider": "test", "model": "test"}

    def __init__(self, model: Model) -> None:
        self.model = model

    def materialize(self) -> Model:
        return self.model


def _agents() -> RuntimeFeatures[object]:
    group = RuntimeFeatures[object]("application")
    group.agent("default", model="default", allow_tools=())
    return group


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ("success", "failure", "cancel", "cancel_cleanup"))
async def test_model_client_request_capture_runtime_closes_owned_client(
    monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    dispatched = asyncio.Event()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        dispatched.set()
        if outcome == "failure":
            return httpx2.Response(400, json={"error": {"message": "invalid"}})
        if outcome.startswith("cancel"):
            await asyncio.Event().wait()
        return _response(request)

    registry, clients = _binding(monkeypatch, handler)
    storage = PersistenceStorage.in_memory()
    features = _agents()
    features.capability(TraceCapability(record_http_bodies=True), scope="runtime")
    async with Persistence.open('default', storage=storage) as persistence_374, Runtime.open(persistence=persistence_374, features=model_features(registry, features)) as runtime:
        with ModelClientRequestRecorder(record_http_bodies=True) as recorder:
            execution = await runtime.agents.get("default").start("hello")
            await asyncio.wait_for(dispatched.wait(), 5)
            if outcome == "cancel_cleanup":
                close = clients[0].aclose

                async def fail_close() -> None:
                    await close()
                    raise RuntimeError("cleanup")

                monkeypatch.setattr(clients[0], "aclose", fail_close)
            if outcome.startswith("cancel"):
                await execution.cancel()
            result = (await execution.wait(timeout_seconds=5)).result
        expected = {"success": ExecutionStatus.SUCCEEDED, "failure": ExecutionStatus.FAILED,
                    "cancel": ExecutionStatus.CANCELLED,
                    "cancel_cleanup": ExecutionStatus.CANCELLED}[outcome]
        assert result.status is expected
        assert recorder.requests == ()
        item = (await execution.model_interactions()).items[0]
        archive = runtime._run_store.read_store(PersistenceDomain.TRACE)
        records = await archive.list_model_interactions(agent_run_id=agent_run_id(
            namespace="default", tenant_id="default", execution_id=item.execution_id, agent_run_seq=item.agent_run_seq,
        ))
        attempts = (await archive.resolve_model_interaction(records[0], include_client_requests=True))[3]
        assert attempts is not None and len(attempts) == 1
        assert len(clients) == 1 and clients[0].is_closed and clients[0].close_calls == 1


class _LifecycleModel(TestModel):
    def __init__(self, failure: str) -> None:
        super().__init__(custom_output_text="done", call_tools=[])
        self.failure = failure
        self.entries = 0
        self.exits: list[BaseException | None] = []
        self.primary = AIError(ErrorCode.MODEL_CONFIG_INVALID)

    async def __aenter__(self) -> "_LifecycleModel":
        self.entries += 1
        if self.failure == "enter":
            raise self.primary
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.exits.append(exc_value)
        if self.failure in {"exit", "request_and_exit"}:
            raise AIError(ErrorCode.INTERNAL_ERROR, safe_details={"phase": "fault_injection"})

    @asynccontextmanager
    async def request_stream(
        self, messages: list[ModelMessage], model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters, run_context: RunContext[object] | None = None,
    ) -> AsyncIterator[StreamedResponse]:
        if self.failure in {"request", "request_and_exit"}:
            raise self.primary
        async with super().request_stream(
            messages, model_settings, model_request_parameters, run_context,
        ) as response:
            yield response


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ("enter", "exit", "request", "request_and_exit"))
async def test_model_client_request_capture_runtime_preserves_custom_model_lifecycle_errors(
    failure: str,
) -> None:
    model = _LifecycleModel(failure)
    registry = _ModelBinding(model)
    async with Persistence.open('default', storage=PersistenceStorage.in_memory()) as persistence_448, Runtime.open(persistence=persistence_448, features=model_features(registry, _agents())) as runtime:
        result = (await runtime.agents.get("default").run("hello", timeout_seconds=5)).result
    assert result.status is ExecutionStatus.FAILED
    expected = ErrorCode.INTERNAL_ERROR if failure == "exit" else ErrorCode.MODEL_CONFIG_INVALID
    assert result.error_code == expected.value
    assert model.entries == 1
    assert len(model.exits) == (0 if failure == "enter" else 1)
    if failure in {"request", "request_and_exit"}:
        assert model.exits[0] is model.primary


@pytest.mark.asyncio
async def test_model_client_request_capture_runtime_leaves_borrowed_client_open() -> None:
    async with _ObservedHttpClient(transport=httpx2.MockTransport(_response)) as client:
        model = OpenAIChatModel("gpt-4o", provider=OpenAIProvider(
            base_url="https://capture.invalid/v1", api_key="test", http_client=client,
        ))
        registry = _ModelBinding(model)
        async with Persistence.open('default', storage=PersistenceStorage.in_memory()) as persistence_468, Runtime.open(persistence=persistence_468, features=model_features(registry, _agents())) as runtime:
            result = (await runtime.agents.get("default").run("hello", timeout_seconds=5)).result
        assert result.status is ExecutionStatus.SUCCEEDED
        assert not client.is_closed and client.close_calls == 0
    assert client.is_closed


@pytest.mark.asyncio
async def test_model_client_request_capture_compaction_reuses_owned_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, clients = _model(monkeypatch, _response)
    journal = ModelRequestJournal(
        source_namespace="workspace", tenant_id="tenant", execution_id="execution", agent_run_id="run",
    )
    phases: list[str] = []
    compaction_requests = []

    async def record(ctx, fact, phase, model, response, error, messages, settings, parameters, streaming, source, client_requests):
        if phase == "completed":
            compaction_requests.extend(client_requests)

    async def observer(ctx, fact, phase, selected_model, response, error) -> None:
        assert selected_model is model and not clients[0].is_closed
        assert error is None
        phases.append(phase)

    history: list[ModelMessage] = []
    for index in range(20):
        history.extend((
            ModelRequest(parts=[UserPromptPart(f"user {index} " + "x" * 240)]),
            ModelResponse(parts=[TextPart(f"answer {index} " + "y" * 240)]),
        ))
    from types import SimpleNamespace

    trace = TraceCapability(record_http_bodies=True)
    services = AgentServices().with_service(TRACE_RUNS, {trace.id: TraceRun(trace.commit, AbstractCapability())})
    deps = SimpleNamespace(services=services)
    agent = Agent(model, capabilities=[trace, CompactionCapability(
        300, limits=PromptLimits(), journal=journal, observer=observer, request_recorder=record,
    )])
    async with model:
        with ModelClientRequestRecorder(record_http_bodies=True) as recorder:
            result = await agent.run("continue", message_history=history, deps=deps)
        assert result.output == "done"
        assert len(clients) == 1 and not clients[0].is_closed
    assert phases == ["started", "completed"]
    assert len(recorder.requests) == 1
    assert len(compaction_requests) == 1
    assert compaction_requests[0].response is not None and compaction_requests[0].response.complete
    assert clients[0].is_closed and clients[0].close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", (False, True))
async def test_web_reads_only_exact_canonical_turn_client_request(tmp_path, monkeypatch, capture):
    import base64

    pytest.importorskip("starlette")
    import httpx

    from linktools.ai.core import TenantAuthorizationPolicy
    from linktools.ai.history import History
    from linktools.ai.persistence.runs import ModelInteractionStateStepArchive
    from linktools.ai.runtime import _agent_executor
    from linktools.ai.web import create_app
    from ._runtime_test_helpers import _wait_for_committed

    dispatched = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        dispatched.append(request.content)
        return _response(request)

    model, _ = _binding(monkeypatch, handler)
    storage = PersistenceStorage.sqlite(tmp_path / "turn-client-request.db")
    features = _agents()
    features.capability(TraceCapability(record_http_bodies=capture), scope="runtime")
    namespace = "canonical-client-request"

    if capture:
        observation = _agent_executor.ModelObservationCapability
        original_init = observation.__init__

        def seed_body_capture(*args, **kwargs):
            # Fixture only: send a small known request through the actual
            # canonical archive writer. Session normally omits raw bodies.
            kwargs["allow_http_bodies"] = True
            original_init(*args, **kwargs)

        monkeypatch.setattr(observation, "__init__", seed_body_capture)

    class SessionAuthorization(TenantAuthorizationPolicy):
        pass

    authorization = SessionAuthorization()
    async with (
        Persistence.open(namespace, storage=storage) as persistence,
        Runtime.open(persistence=persistence, features=model_features(model, features),
                     authorization=authorization) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("chat", principal=principal, idempotency_key="open")
        await runtime.sessions.create_turn_session("other", principal=principal, idempotency_key="open-other")
        turn = await runtime.sessions.start_turn(
            "chat", "原始\n exact wire", agent="default", principal=principal, idempotency_key="turn",
        )
        turn_id = turn.key.turn_id
        assert (await turn.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
        await _wait_for_committed(
            lambda: runtime.history.turn_model_interactions("chat", turn_id, principal=principal),
            lambda page: any(item["status"] == "SUCCEEDED" for item in page.items),
        )

    body_reads = []
    original_resolve = ModelInteractionStateStepArchive.resolve_model_interactions

    async def resolve(archive, items, **flags):
        body_reads.append((tuple((item.agent_run_id, item.model_request_seq) for item in items), flags))
        return await original_resolve(archive, items, **flags)

    monkeypatch.setattr(ModelInteractionStateStepArchive, "resolve_model_interactions", resolve)
    async with (
        Persistence.open(namespace, storage=storage, read_only=True) as persistence,
        History.open(persistence=persistence, authorization=authorization) as history,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(history=history, local_workspace=True)),
                          base_url="http://127.0.0.1:8765") as browser,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(history=history, local_workspace=False)),
                          base_url="http://127.0.0.1:8765") as remote,
    ):
        params = {"session_id": "chat", "turn_id": turn_id, "models": "true"}
        raw = {"include_client_requests": "true", "model_request_seq": "1"}
        summary = await browser.get("/api/session", params=params)
        assert summary.status_code == 200, summary.text
        [metadata] = summary.json()["items"]
        assert not metadata["client_requests_included"] and metadata["client_requests"] is None

        invalid = await browser.get("/api/session", params={**params, "include_client_requests": "true"})
        assert invalid.status_code == 400 and invalid.json()["code"] == "REQUEST_FIELD_INVALID", invalid.text
        for response in (
            await remote.get("/api/session", params={**params, **raw}),
            await browser.get("/api/session", params={**params, **raw, "session_id": "other"}),
        ):
            assert response.status_code == 404 and response.json()["code"] == "AUTHORIZATION_DENIED", response.text
        assert not body_reads

        exact = await browser.get("/api/session", params={**params, **raw})
        assert exact.status_code == 200, exact.text
        assert exact.headers["cache-control"] == "private, no-store"
        [item] = exact.json()["items"]
        assert exact.json()["next_cursor"] is None
        assert (item["turn_id"], item["agent_run_seq"], item["model_request_seq"]) == (turn_id, 1, 1)
        assert item["client_requests_included"] and not item["content_included"]
        assert item["request"] == {} and item["response"] is None
        assert body_reads == [(((turn_id, 1),), {"include_content": False, "include_client_requests": True})]
        [wire] = dispatched
        [attempt] = item["client_requests"]
        if capture:
            assert base64.b64decode(attempt["body"]) == wire
            assert b"connection-secret-never-captured" not in exact.content
        else:
            assert attempt["body"] is None and not attempt["record_http_bodies"]
