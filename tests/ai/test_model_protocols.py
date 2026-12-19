#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Native SDK protocols retain their own request and recovery semantics."""

import json
from collections.abc import Callable

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from linktools.ai.errors import AIError
from linktools.ai.agent._model_resolver import _ModelResolver
from linktools.ai.model import ModelClientRequestRecorder, ModelBinding, create_model_binding, validate_model_input
from linktools.ai.model import _anthropic, _openai
from linktools.ai.model.messages import decode_model_messages, encode_model_messages


PROTOCOLS = [('openai', 'openai', 'gpt-4o'),
             ('openai_responses', 'openai-responses', 'gpt-5'),
             ('anthropic', 'anthropic', 'claude-opus-4-5')]


def model_binding(monkeypatch: pytest.MonkeyPatch, kind: str, model: str, handler: Callable,
             **options: object) -> tuple[ModelBinding, list[httpx2.AsyncClient]]:
    module = _anthropic if kind == 'anthropic' else _openai
    clients = []
    sdk_profile = options.pop('sdk_profile', None)
    if sdk_profile is not None:
        provider = module.AnthropicProvider if kind == 'anthropic' else module.OpenAIProvider
        native_profile = provider.model_profile
        monkeypatch.setattr(provider, 'model_profile', staticmethod(
            lambda name: {**(native_profile(name) or {}), **sdk_profile}))

    def client(**kwargs: object) -> httpx2.AsyncClient:
        result = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **kwargs)
        clients.append(result)
        return result

    monkeypatch.setattr(module, 'DefaultAsyncHttpxClient', client)
    return create_model_binding(
        api=kind.replace('_', '-'),
        model=model,
        api_key='fixture-secret',
        base_url='https://model.invalid/v1',
        max_retries=options.pop('max_retries', 0),
        retry_delay=0,
        settings={'max_tokens': 128, **options.pop('settings', {})},
        **options,
    ), clients


def response(api: str, *, tool: bool = False) -> dict:
    if api == 'openai':
        message = {'role': 'assistant', 'content': None if tool else 'answer'}
        if tool:
            message.update(reasoning_content='returned thinking', tool_calls=[{
                'id': 'call-1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{"key":1}'}}])
        return {'id': 'chat-1', 'object': 'chat.completion', 'created': 1, 'model': 'gpt-4o',
                'choices': [{'index': 0, 'message': message, 'finish_reason': 'tool_calls' if tool else 'stop'}]}
    if api == 'openai-responses':
        output = [{'type': 'reasoning', 'id': 'rs-1', 'summary': [{'type': 'summary_text', 'text': 'brief summary'}],
                   'encrypted_content': 'opaque-reasoning'},
                  {'type': 'function_call', 'id': 'fc-1', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{"key":1}', 'status': 'completed'}] if tool else [
                  {'type': 'message', 'id': 'msg-1', 'role': 'assistant', 'status': 'completed',
                   'content': [{'type': 'output_text', 'text': 'answer', 'annotations': []}]}]
        return {'id': 'resp-1', 'object': 'response', 'created_at': 1, 'model': 'gpt-5', 'status': 'completed',
                'output': output, 'parallel_tool_calls': True, 'tool_choice': 'auto', 'tools': []}
    content = [{'type': 'thinking', 'thinking': 'returned thinking', 'signature': 'signed'},
               {'type': 'redacted_thinking', 'data': 'opaque'},
               {'type': 'tool_use', 'id': 'call-1', 'name': 'lookup', 'input': {'key': 1}}] if tool else [{'type': 'text', 'text': 'answer'}]
    return {'id': 'msg-1', 'type': 'message', 'role': 'assistant', 'model': 'claude-opus-4-5',
            'content': content, 'stop_reason': 'tool_use' if tool else 'end_turn', 'stop_sequence': None,
            'usage': {'input_tokens': 5, 'output_tokens': 3}}


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,api,model_name', PROTOCOLS)
async def test_native_tool_turn_survives_durable_restore_and_client_reentry(monkeypatch, kind, api, model_name):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=response(api, tool=len(sent) == 1))

    profile = {'openai_chat_thinking_field': 'reasoning_content', 'openai_chat_send_back_thinking_parts': 'field'} if kind == 'openai' else None
    models, clients = model_binding(monkeypatch, kind, model_name, handler, sdk_profile=profile)
    resolver = _ModelResolver({"default": models})
    binding = resolver.resolve('default')
    contract = json.loads(json.dumps(dict(binding.contract)))
    restored = resolver.resolve('default').materialize()
    params = ModelRequestParameters(function_tools=[ToolDefinition(name='lookup', parameters_json_schema={'type': 'object', 'properties': {'key': {'type': 'integer'}}})])
    initial = [ModelRequest(parts=[UserPromptPart('find')])]
    with ModelClientRequestRecorder(record_http_bodies=True) as capture:
        async with restored:
            first = await restored.request(initial, None, params)
        assert clients[-1].is_closed
        assert any(isinstance(part, ThinkingPart) for part in first.parts)
        call = next(part for part in first.parts if isinstance(part, ToolCallPart))
        history = decode_model_messages(encode_model_messages(tuple(initial + [first,
            ModelRequest(parts=[ToolReturnPart(call.tool_name, 'found', tool_call_id=call.tool_call_id)])])))
        async with restored:
            final = await restored.request(list(history), None, params)
    assert final.parts[0].content == 'answer'
    assert all(client.is_closed for client in clients) and len(clients) == 2
    assert [attempt.api for attempt in capture.requests] == [api, api]
    assert all(attempt.response.complete for attempt in capture.requests)
    assert 'fixture-secret' not in repr(capture.requests)
    outgoing = json.dumps(sent[1])
    assert 'found' in outgoing
    if kind == 'openai_responses':
        assert 'opaque-reasoning' in outgoing and 'brief summary' in outgoing
        assert 'input' in sent[1] and 'messages' not in sent[1]
    elif kind == 'anthropic':
        assert 'signed' in outgoing and 'opaque' in outgoing
    else:
        assert 'returned thinking' in outgoing


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,api,model_name', PROTOCOLS)
async def test_public_registration_matches_model_type_and_restores(kind, api, model_name):
    from linktools.ai.runtime import RuntimeFeatures
    binding = create_model_binding(api=api, model=model_name)
    features = RuntimeFeatures()
    features.model("selected", binding)
    sources = (await features.resolve()).models
    resolver = _ModelResolver(sources)
    actual = sources["selected"].contract
    assert actual == binding.contract
    assert actual.get("api", "openai") == api
    assert resolver.resolve("selected").contract == actual
    if api == "openai":
        assert "api" not in actual
    elif api == "anthropic":
        assert resolver.resolve("selected").contract == actual


def test_extension_body_is_explicit_frozen_and_contract_owned():
    expected = {'provider': 'openai', 'model_identity': 'openai:same', 'settings': {}, 'input_mime_types': []}
    assert create_model_binding(api="openai", model='same').contract == expected
    declaration = {'thinking': {'type': 'enabled', 'budget_tokens': 2048}}
    binding = create_model_binding(api="openai", model='same', settings={"extra_body": declaration})
    declaration['thinking']['budget_tokens'] = 4096
    assert binding.contract['settings']['extra_body']['thinking']['budget_tokens'] == 2048
    exposed = binding.contract
    exposed['settings']['extra_body']['thinking']['budget_tokens'] = 8192
    assert binding.contract['settings']['extra_body']['thinking']['budget_tokens'] == 2048
    assert create_model_binding(api="openai-responses", model='same').contract != expected
    assert _ModelResolver({'default': binding}).resolve('default') is binding
    for invalid in ({'value': object()}, {'value': float('nan')}):
        with pytest.raises((TypeError, ValueError)):
            create_model_binding(api="openai", model='same', settings={"extra_body": invalid})


@pytest.mark.parametrize('kind,accepted,rejected', [
    ('openai', 'audio/wav', 'video/mp4'),
    ('openai_responses', 'application/pdf', 'audio/wav'),
    ('anthropic', 'text/plain', 'audio/wav'),
])
def test_native_protocol_input_encoding_is_distinct(monkeypatch, kind, accepted, rejected):
    binding = create_model_binding(api=kind.replace('_', '-'), model='unknown', input_types=['audio', 'video', 'document'])
    validate_model_input(binding, accepted)
    with pytest.raises(AIError):
        validate_model_input(binding, rejected)
    monkeypatch.setattr(_openai.OpenAIProvider, "model_profile", staticmethod(
        lambda model: {"openai_chat_supports_document_input": False}))
    chat = create_model_binding(api="openai", model='unknown', input_types=['document'])
    with pytest.raises(AIError):
        validate_model_input(chat, 'application/pdf')


def stream_events(api: str) -> list[bytes]:
    if api == 'openai':
        from .test_model_client_response_capture import _EVENT, _DONE
        return [_EVENT, _DONE]
    if api == 'openai-responses':
        final = response(api)
        events = [
            {'type': 'response.created', 'response': {**final, 'status': 'in_progress', 'output': []}},
            {'type': 'response.output_item.added', 'output_index': 0, 'item': {**final['output'][0], 'content': []}},
            {'type': 'response.content_part.added', 'output_index': 0, 'content_index': 0, 'item_id': 'msg-1', 'part': {'type': 'output_text', 'text': '', 'annotations': []}},
            {'type': 'response.output_text.delta', 'output_index': 0, 'content_index': 0, 'item_id': 'msg-1', 'delta': 'answer'},
            {'type': 'response.output_item.done', 'output_index': 0, 'item': final['output'][0]},
            {'type': 'response.completed', 'response': final},
        ]
    else:
        final = response(api)
        events = [
            {'type': 'message_start', 'message': {**final, 'content': [], 'stop_reason': None}},
            {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
            {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'answer'}},
            {'type': 'content_block_stop', 'index': 0},
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None}, 'usage': {'output_tokens': 3}},
            {'type': 'message_stop'},
        ]
    return [('event: '+event['type']+'\ndata: '+json.dumps(event)+'\n\n').encode() for event in events]


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,api,model_name', PROTOCOLS)
async def test_native_stream_observation_and_http_retry_are_not_multiplied(monkeypatch, kind, api, model_name):
    from .test_model_client_response_capture import _Stream, _invoke
    source = _Stream(stream_events(api))
    sent = []

    def handler(request):
        sent.append(request.content)
        if len(sent) == 1:
            return httpx2.Response(429, json={'error': {'type': 'rate_limit_error', 'message': 'retry'}})
        return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, stream=source)

    models, clients = model_binding(monkeypatch, kind, model_name, handler, max_retries=1)
    model = models.materialize()
    with ModelClientRequestRecorder(record_http_bodies=True) as capture:
        async with model:
            await _invoke(model, True)
    assert len(sent) == 2 and len(capture.requests) == 2
    assert capture.requests[0].response.status_code == 429
    assert capture.requests[1].response.complete
    assert capture.requests[1].response.body == b''.join(source.received)
    assert source.closes == 1 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,api,model_name', PROTOCOLS)
@pytest.mark.parametrize('record_http_bodies', [False, True])
async def test_native_partial_stream_is_not_replayed(monkeypatch, kind, api, model_name, record_http_bodies):
    from .test_model_client_response_capture import _Stream, _invoke
    from pydantic_ai.exceptions import ModelAPIError
    source = _Stream(stream_events(api)[:-1] + [httpx2.RemoteProtocolError('incomplete chunked read')])
    sent = []

    def handler(request):
        sent.append(request.content)
        return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, stream=source)

    models, _ = model_binding(monkeypatch, kind, model_name, handler, max_retries=1)
    model = models.materialize()
    with ModelClientRequestRecorder(record_http_bodies=record_http_bodies) as capture:
        async with model:
            with pytest.raises((ModelAPIError, httpx2.RemoteProtocolError)):
                await _invoke(model, True)
    assert len(sent) == 1
    assert capture.requests[0].response.body == (b''.join(source.received) if record_http_bodies else None)
    assert not capture.requests[0].response.complete
    diagnostics = capture.requests[0].diagnostics
    assert diagnostics['received_bytes'] == sum(map(len, source.received))
    assert diagnostics['read_outcome'] == 'error'
    assert diagnostics['read_error_type'] == 'httpx2.RemoteProtocolError'
    assert diagnostics['headers_received_ns'] <= diagnostics['first_chunk_ns'] <= diagnostics['last_chunk_ns']
    assert diagnostics['last_chunk_ns'] <= diagnostics['close_started_ns'] <= diagnostics['close_finished_ns']
    assert ('protocol_terminal' in diagnostics) is record_http_bodies
    assert diagnostics.get('protocol_terminal') is None


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,api,model_name', PROTOCOLS)
async def test_native_attachments_are_encoded_and_bodies_stay_off_by_default(monkeypatch, kind, api, model_name):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=response(api))

    models, _ = model_binding(monkeypatch, kind, model_name, handler, input_types=['image'])
    model = models.materialize()
    with ModelClientRequestRecorder() as capture:
        async with model:
            await model.request([ModelRequest(parts=[UserPromptPart(['image', BinaryContent(b'fixture-image', media_type='image/png')])])], None, ModelRequestParameters())
    assert 'Zml4dHVyZS1pbWFnZQ==' in json.dumps(sent[0])
    assert capture.requests[0].api == api
    assert capture.requests[0].body is None and capture.requests[0].response.body is None

@pytest.mark.asyncio
@pytest.mark.parametrize("factory,api,name", PROTOCOLS)
async def test_native_structured_output_uses_sdk_adapter(monkeypatch, factory, api, name):
    from pydantic import BaseModel
    from pydantic_ai import Agent, NativeOutput
    class Answer(BaseModel):
        value: int
    def handler(request):
        body = response(api, tool=False)
        if api == "openai": body["choices"][0]["message"]["content"] = '{"value":7}'
        elif api == "openai-responses": body["output"][0]["content"][0]["text"] = '{"value":7}'
        else: body["content"][0]["text"] = '{"value":7}'
        return httpx2.Response(200, json=body)
    models, clients = model_binding(monkeypatch, factory, name, handler)
    async with Agent(models.materialize(), output_type=NativeOutput(Answer)) as agent:
        result = await agent.run("Return seven")
    assert result.output.value == 7
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("factory,api,name", PROTOCOLS)
async def test_native_cancelled_stream_preserves_partial_observation(monkeypatch, factory, api, name):
    import asyncio
    ready = asyncio.Event()
    class Paused(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield stream_events(api)[0]
            ready.set()
            await asyncio.Event().wait()
    models, clients = model_binding(monkeypatch, factory, name,
        lambda request: httpx2.Response(200, headers={"content-type":"text/event-stream"}, stream=Paused()))
    async def consume(model):
        async with model.request_stream([ModelRequest(parts=[UserPromptPart("Hello")])], None, ModelRequestParameters()) as stream:
            async for _ in stream: pass
    async with models.materialize() as model:
        with ModelClientRequestRecorder(record_http_bodies=True) as recorder:
            task = asyncio.create_task(consume(model))
            await ready.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
        assert not recorder.requests[0].response.complete
    assert len(recorder.requests) == 1 and all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["cancel", "timeout"])
async def test_anthropic_gateway_interrupted_tool_continuation_closes_before_client_exit(
    monkeypatch, termination,
):
    import asyncio

    from pydantic_ai.exceptions import ModelRequestTimeout
    from pydantic_ai.messages import PartStartEvent

    observed = asyncio.Event()
    sent = []

    class PausedContinuation(httpx2.AsyncByteStream):
        closes = 0

        async def __aiter__(self):
            for event in stream_events("anthropic")[:3]:
                yield event
            await asyncio.Event().wait()

        async def aclose(self):
            self.closes += 1

    paused = PausedContinuation()
    gateway_model = "qwen3.8-flash"

    def handler(request):
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            initial = response("anthropic", tool=True)
            initial["model"] = gateway_model
            initial["content"] = [initial["content"][0], initial["content"][-1]]
            initial["content"][0]["signature"] = ""
            return httpx2.Response(200, json=initial)
        if len(sent) == 2:
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=paused)
        return httpx2.Response(200, json={**response("anthropic"), "model": gateway_model})

    async def observe(_ctx, events):
        async for event in events:
            if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                observed.set()

    binding, clients = model_binding(
        monkeypatch, "anthropic", gateway_model, handler, max_retries=1,
        profile={"anthropic_replay_unsigned_thinking": True},
    )
    messages = [ModelRequest(parts=[UserPromptPart("check")])]
    async with binding.materialize() as model:
        agent = Agent(model)

        @agent.tool_plain
        def lookup(key: int) -> str:
            return f"found {key}"

        params = ModelRequestParameters(function_tools=[
            ToolDefinition(name="lookup", parameters_json_schema={"type": "object"}),
        ])
        first = await model.request(messages, None, params)
        call, = (part for part in first.parts if isinstance(part, ToolCallPart))
        history = [*messages, first, ModelRequest(parts=[
            ToolReturnPart("lookup", "found", tool_call_id=call.tool_call_id),
        ])]
        settings = {"request_timeout": 1.0} if termination == "timeout" else None
        task = asyncio.create_task(agent.run(
            message_history=history, model_settings=settings, event_stream_handler=observe,
        ))
        try:
            await asyncio.wait_for(observed.wait(), timeout=5)
            if termination == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(ModelRequestTimeout):
                    await asyncio.wait_for(task, timeout=5)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        assert len(sent) == 2 and paused.closes == 1
        assert len(clients) == 1 and not clients[0].is_closed
        blocks = [(m["role"], b) for m in sent[1]["messages"] for b in m["content"]]
        assert [(r, b["signature"]) for r, b in blocks if b["type"] == "thinking"] == [("assistant", "")]
        assert [b["tool_use_id"] for _, b in blocks if b["type"] == "tool_result"] == [call.tool_call_id]

        fresh = await model.request([ModelRequest(parts=[UserPromptPart("fresh")])], None, params)
        assert fresh.parts[0].content == "answer"
        assert len(sent) == 3 and len(clients) == 1
        assert "returned thinking" not in json.dumps(sent[2]["messages"])
    assert clients[0].is_closed and paused.closes == 1


def test_model_declaration_inspection_does_not_open_connections(monkeypatch):
    binding = create_model_binding(api="openai", model="gpt-5", api_key="secret", settings={"extra_body": {"custom": True}})
    monkeypatch.setattr(_openai, "DefaultAsyncHttpxClient", lambda **kwargs: pytest.fail("declaration read created client"))
    resolver = _ModelResolver({"default": binding, "alias": binding})
    assert resolver.resolve("alias").contract == binding.contract


@pytest.mark.asyncio
@pytest.mark.parametrize("factory,api,name", PROTOCOLS)
async def test_web_protocol_diagnostics_and_native_history_after_agent_removal(monkeypatch, tmp_path, factory, api, name):
    from linktools.ai.capability import SessionCapability, TraceCapability
    from linktools.ai.core import ExecutionStatus, TenantAuthorizationPolicy
    from linktools.ai.runtime import Runtime, RuntimeFeatures
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.web import create_app
    from .test_web_console_viewers import _client
    from .test_model_client_response_capture import _Stream
    def handler(request):
        if json.loads(request.content).get("stream"):
            return httpx2.Response(200, headers={"content-type":"text/event-stream"}, stream=_Stream(stream_events(api)))
        return httpx2.Response(200, json=response(api))
    models, clients = model_binding(monkeypatch, factory, name, handler)
    features = RuntimeFeatures("app")
    features.model("default", models)
    features.agent("old", model="default", allow_tools=())
    features.capability(TraceCapability(), scope="runtime")
    features.capability(SessionCapability(checkpoints=True), scope="runtime")
    class HostAuthorization(TenantAuthorizationPolicy):
        pass

    authorization = HostAuthorization()
    storage = PersistenceStorage.from_root(tmp_path / "state", exclusive_writer=True)
    async with (
        Persistence.open("default", storage=storage) as persistence,
        Runtime.open(persistence=persistence, features=features, authorization=authorization) as runtime,
    ):
        agent = runtime.agents.get("old")
        actor = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=actor)
        turn = await runtime.sessions.start_turn("session", "Hello", principal=actor, agent=agent,
                                            idempotency_key="hello", thinking=False)
        assert (await turn.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
        # Raw client request diagnostics belong to independent Execution, not Session Trace.
        async with _client(create_app(runtime=runtime)) as http:
            execution = await agent.start("Hello", thinking=False)
            result = await execution.wait()
            assert result.result.status is ExecutionStatus.SUCCEEDED, result
            content = await http.get(f"/api/executions/{execution.execution_id}/models", params={"include_content":"true","include_client_requests":"true"})
            assert content.status_code == 200, content.text
            items = content.json()["items"]
            assert items and items[0]["content_included"] and items[0]["request"]
            assert items[0]["client_requests"][0]["api"] == api
            assert items[0]["client_requests"][0]["body"] is None
    assert all(client.is_closed for client in clients)
    # Historical sessions remain readable when their agent is no longer registered.
    replacement = RuntimeFeatures("app")
    replacement.model("default", models)
    replacement.agent("replacement", model="default", allow_tools=())
    replacement.capability(TraceCapability(), scope="runtime")
    async with (
        Persistence.open("default", storage=storage) as persistence,
        Runtime.open(persistence=persistence, features=replacement, authorization=authorization) as runtime,
    ):
        page = await runtime.history.turn_session("session", principal=actor)
        assert page["session"]["session_id"] == "session"
        item, = page["timeline"]["items"]
        assert item["turn_id"] == turn.key.turn_id
        assert item["user_input"]["prompt"] == "Hello"


@pytest.mark.parametrize('kind,api,model_name', PROTOCOLS)
def test_generic_factory_forwards_all_options(monkeypatch, kind, api, model_name):
    from linktools.ai.model import _factory
    module = _anthropic if api == "anthropic" else _openai
    name = {"openai": "_OpenAIModelBinding", "openai-responses": "_OpenAIResponsesModelBinding", "anthropic": "_AnthropicModelBinding"}[api]
    sentinel, received = object(), {}
    def construct(**kwargs):
        received.update(kwargs)
        return sentinel
    monkeypatch.setattr(module, name, construct)
    options = dict(model=model_name, input_types=("image",), settings={"extra_body": {"custom": True}, "timeout": 9, "max_tokens": 99},
                   profile={"mimics_assistant_message_formatting": False, "context_window": 131072},
                   base_url="https://model.invalid/v1", api_key="fixture-secret",
                   max_retries=3, retry_delay=0.2, retry_max_delay=120, retry_backoff_factor=4)
    assert create_model_binding(api=api, **options) is sentinel
    assert received == {**{k: v for k, v in options.items() if k != "settings"}, "model_settings": options["settings"]}


@pytest.mark.parametrize('api', ['', 'openai-chat', 'anthropic-messages', 'unknown-secret', None, {}])
def test_generic_factory_rejects_invalid_api_without_echoing_values(api):
    from linktools.ai.errors import ErrorCode
    with pytest.raises(AIError) as caught:
        create_model_binding(api=api, model='fixture-model', api_key='fixture-secret')
    assert caught.value.code == ErrorCode.MODEL_CONFIG_INVALID
    assert caught.value.safe_details == {"reason": "unsupported_model_api"}
    assert 'fixture-secret' not in str(caught.value)
    assert 'unknown-secret' not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,api,name", PROTOCOLS)
async def test_factory_overrides_profile_without_replacing_sdk_defaults(monkeypatch, kind, api, name):
    default, _ = model_binding(monkeypatch, kind, name, lambda _: pytest.fail("unexpected request"))
    profile = {"mimics_assistant_message_formatting": False, "supports_json_schema_output": False, "context_window": 65536}
    binding, _ = model_binding(
        monkeypatch, kind, name, lambda _: pytest.fail("unexpected request"),
        profile=profile,
    )
    profile["mimics_assistant_message_formatting"] = True
    contract = json.loads(json.dumps(binding.contract))
    assert contract["profile"] == {
        "mimics_assistant_message_formatting": False, "supports_json_schema_output": False, "context_window": 65536,
    }
    assert "context_window" not in contract
    assert "profile" not in default.contract and "profile" not in contract["settings"]
    binding.contract["profile"]["mimics_assistant_message_formatting"] = True
    async with default.materialize() as original, binding.materialize() as custom:
        assert custom.profile["mimics_assistant_message_formatting"] is False
        assert custom.profile["supports_json_schema_output"] is False
        assert custom.context_window == 65536
        assert custom.profile["supports_tools"] == original.profile["supports_tools"]


def test_context_window_is_not_a_request_setting():
    with pytest.raises(ValueError, match=r"Use profile\.context_window"):
        create_model_binding(api="anthropic", model="fixture", settings={"context_window": 65536})


def test_profile_rejects_non_json_objects():
    with pytest.raises(TypeError, match="JSON"):
        create_model_binding(api="anthropic", model="fixture", profile={"override": object()})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile,signature,role,block_type",
    [
        (None, "", "user", "text"),
        ({"anthropic_replay_unsigned_thinking": True}, "", "assistant", "thinking"),
        ({"anthropic_replay_unsigned_thinking": True}, "fixture-signature", "assistant", "thinking"),
        ({"mimics_assistant_message_formatting": False}, "", "assistant", "text"),
        ({"mimics_assistant_message_formatting": False}, "fixture-signature", "assistant", "thinking"),
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
async def test_anthropic_profile_places_replayed_thinking_in_assistant(
    monkeypatch, profile, signature, role, block_type, streaming,
):
    from copy import deepcopy

    from anthropic import AsyncAnthropic

    sdk_messages = []
    sent = []
    post = AsyncAnthropic.post

    async def record_sdk_messages(client, path, *, body=None, **kwargs):
        if isinstance(body, dict) and "messages" in body:
            sdk_messages.append(deepcopy(body["messages"]))
        return await post(client, path, body=body, **kwargs)

    monkeypatch.setattr(AsyncAnthropic, "post", record_sdk_messages)

    def handler(request):
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            initial = response("anthropic", tool=True)
            initial["content"][0]["signature"] = signature
            if not signature:
                initial["content"].pop(1)
            return httpx2.Response(200, json=initial)
        if streaming:
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content=b"".join(stream_events("anthropic")))
        return httpx2.Response(200, json=response("anthropic"))

    binding, _ = model_binding(
        monkeypatch, "anthropic", "claude-opus-4-5", handler,
        profile={"context_window": 65536, **(profile or {})},
    )
    messages = [ModelRequest(parts=[UserPromptPart("check")])]
    params = ModelRequestParameters(function_tools=[
        ToolDefinition(name="lookup", parameters_json_schema={"type": "object"}),
    ])
    async with binding.materialize() as model:
        first = await model.request(messages, None, params)
        call, = (part for part in first.parts if isinstance(part, ToolCallPart))
        messages += [first, ModelRequest(parts=[ToolReturnPart("lookup", "found", tool_call_id=call.tool_call_id)])]
        if streaming:
            async with model.request_stream(messages, None, params) as result:
                async for _ in result:
                    pass
                final = result.get()
        else:
            final = await model.request(messages, None, params)
    assert final.parts[0].content == "answer"
    blocks = [(m["role"], b) for m in sent[-1]["messages"] for b in m["content"]]
    assert [(r, b["type"]) for r, b in blocks
            if "returned thinking" in b.get("text", "") or b.get("thinking") == "returned thinking"] == [
        (role, block_type),
    ]
    assert [(r, b["tool_use_id"]) for r, b in blocks if b["type"] == "tool_result"] == [("user", "call-1")]
    assert all("profile" not in body and "context_window" not in body for body in sent)
    if block_type == "thinking":
        prepared = [(m["role"], b) for m in sdk_messages[-1] for b in m["content"] if b["type"] == "thinking"]
        expected = [(r, b) for r, b in blocks if b["type"] == "thinking"]
        if not signature and not prepared:
            pytest.xfail("#405: gateway thinking is still assembled after SDK request construction")
        assert prepared == expected


@pytest.mark.asyncio
async def test_gateway_token_precounter_uses_same_tool_continuation_as_model(monkeypatch):
    sent = []

    def handler(request):
        messages = json.loads(request.content)["messages"]
        counting = request.url.path.endswith("/count_tokens")
        continuation = any(part["type"] == "tool_result"
                           for message in messages for part in message["content"])
        sent.append((counting, continuation, messages))
        if counting:
            return httpx2.Response(200, json={"input_tokens": 20})
        model_response = {**response("anthropic", tool=not continuation), "model": "resolved-model-snapshot"}
        if not continuation:
            model_response["content"] = [model_response["content"][0], model_response["content"][-1]]
            del model_response["content"][0]["signature"]
        return httpx2.Response(200, json=model_response)

    binding, _ = model_binding(
        monkeypatch, "anthropic", "claude-opus-4-5", handler,
        profile={"anthropic_replay_unsigned_thinking": True},
    )
    async with binding.materialize() as model:
        agent = Agent(model)

        @agent.tool_plain
        def lookup(key: int) -> str:
            return f"found {key}"

        result = await agent.run("check", usage_limits=UsageLimits(count_tokens_before_request=True))

    assert result.output == "answer"
    assert any(isinstance(m, ModelResponse) and m.model_name == "resolved-model-snapshot" for m in result.all_messages())
    assert "linktools.anthropic.requested_model" not in json.dumps(sent)
    assert [(counting, continuation) for counting, continuation, _ in sent] == [
        (True, False), (False, False), (True, True), (False, True),
    ]
    assert sent[2][2] == sent[3][2]
    assert [
        (message["role"], part) for message in sent[3][2]
        for part in message["content"] if part["type"] == "thinking"
    ] == [("assistant", {"type": "thinking", "thinking": "returned thinking"})]
    assert any(
        isinstance(part, ThinkingPart) and part.signature is None
        for message in result.all_messages() for part in message.parts
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["same", "other-url", "other-model", "unverified", "legacy", "incomplete"])
@pytest.mark.parametrize("has_empty_signature", [False, True])
async def test_gateway_streaming_unsigned_thinking_is_replayed_only_to_its_route(
    monkeypatch, source, has_empty_signature,
):
    from dataclasses import replace

    initial = {**response("anthropic", tool=True), "model": "resolved-model-snapshot"}
    tool = initial["content"][-1]
    events = [
        {"type": "message_start", "message": {**initial, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "thinking", "thinking": "", **({"signature": ""} if has_empty_signature else {})}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "gateway thought"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": tool},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
         "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    ]
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            payload = "".join("event: " + event["type"] + "\ndata: " + json.dumps(event) + "\n\n" for event in events)
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=payload.encode())
        return httpx2.Response(200, json=response("anthropic"))

    binding, _ = model_binding(monkeypatch, "anthropic", "claude-opus-4-5", handler,
                               profile={"anthropic_replay_unsigned_thinking": True})
    other_binding = create_model_binding(
        api="anthropic", model=initial["model"], api_key="fixture-secret",
        base_url="https://model.invalid/v1", profile={"anthropic_replay_unsigned_thinking": True},
    )
    params = ModelRequestParameters(function_tools=[
        ToolDefinition(name="lookup", parameters_json_schema={"type": "object"}),
    ])
    messages = [ModelRequest(parts=[UserPromptPart("check")])]
    async with binding.materialize() as model, other_binding.materialize() as other_model:
        async with model.request_stream(messages, None, params) as stream:
            async for _ in stream:
                pass
            first = stream.get()
        think, = (p for p in first.parts if isinstance(p, ThinkingPart))
        call, = (p for p in first.parts if isinstance(p, ToolCallPart))
        assert think.content == "gateway thought"
        assert think.signature == ("" if has_empty_signature else None)
        assert first.provider_url
        assert first.model_name == initial["model"]
        first, = decode_model_messages(encode_model_messages([first]))
        assert isinstance(first, ModelResponse)
        assert first.parts[0] == think
        previous = replace(first, **{
            "same": {}, "other-url": {"provider_url": "https://another.invalid/v1"},
            "other-model": {}, "unverified": {"provider_url": None},
            "legacy": {"metadata": None, "model_name": model.model_name},
            "incomplete": {"state": "incomplete"},
        }[source])
        target = other_model if source == "other-model" else model
        await target.request([*messages, previous, ModelRequest(parts=[
            ToolReturnPart(call.tool_name, "found", tool_call_id=call.tool_call_id),
        ])], None, params)
    assert bodies[0]["model"] == "claude-opus-4-5"
    assert bodies[1]["model"] == (initial["model"] if source == "other-model" else bodies[0]["model"])
    wire = bodies[-1]["messages"]
    thinking = [(m["role"], p) for m in wire for p in m["content"] if p["type"] == "thinking"]
    expected = {"type": "thinking", "thinking": "gateway thought"}
    if has_empty_signature:
        expected["signature"] = ""
    assert thinking == ([("assistant", expected)] if source == "same" else [])
    if source == "same":
        assistant, = (m for m in wire if m["role"] == "assistant")
        assert [p["type"] for p in assistant["content"]] == ["thinking", "tool_use"]
        assert assistant["content"][1]["id"] == call.tool_call_id
    assert [(m["role"], p["tool_use_id"]) for m in wire for p in m["content"] if p["type"] == "tool_result"] == [
        ("user", call.tool_call_id),
    ]
    assert first.parts[0] == think
    assert "linktools.anthropic.requested_model" not in json.dumps(bodies)


@pytest.mark.asyncio
async def test_gateway_unsigned_replay_rejects_server_thread_mode(monkeypatch):
    def handler(_request):
        pytest.fail("thread conflict must be rejected before send")

    binding, _ = model_binding(
        monkeypatch, "anthropic", "claude-sonnet-4-6", handler,
        profile={"anthropic_replay_unsigned_thinking": True},
    )
    async with binding.materialize() as model:
        with pytest.raises(ValueError, match="requires full Anthropic message history"):
            await model.request([ModelRequest(parts=[UserPromptPart("check")])],
                                {"anthropic_previous_message_id": "auto"}, ModelRequestParameters())


@pytest.mark.asyncio
@pytest.mark.parametrize("signature", ["fixture-signed", None, ""])
async def test_gateway_thinking_tail_keeps_sdk_cache_boundary(monkeypatch, signature):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        model_response = response("anthropic")
        if len(bodies) == 1:
            block = {"type": "thinking", "thinking": "gateway thought"}
            if signature is not None:
                block["signature"] = signature
            model_response["content"].append(block)
        return httpx2.Response(200, json=model_response)

    binding, _ = model_binding(
        monkeypatch, "anthropic", "claude-sonnet-4-6", handler,
        profile={"anthropic_replay_unsigned_thinking": True},
        settings={"anthropic_cache_messages": "1h"},
    )
    async with binding.materialize() as model:
        messages = [ModelRequest(parts=[UserPromptPart("check")])]
        previous = await model.request(messages, None, ModelRequestParameters())
        thought = previous.parts[-1]
        await model.request([*messages, previous], None, ModelRequestParameters())

    block = {"type": "thinking", "thinking": "gateway thought"}
    if signature is not None:
        block["signature"] = signature
    assert bodies[-1]["messages"][-1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "answer", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            block,
        ],
    }
    assert previous.parts[-1] is thought
