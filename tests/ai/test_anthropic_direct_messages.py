#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test native Anthropic request assembly without a history projection or HTTP rewrite."""

import json

import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import BinaryContent, ModelRequest, ToolReturnPart, UserPromptPart

from linktools.ai.model._anthropic_messages import assemble_anthropic_messages, decode_anthropic_response
from linktools.ai.model.messages import decode_model_messages, encode_model_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("signature", ["", "fixture-proof"])
async def test_direct_anthropic_continuation_keeps_original_blocks_and_real_receipt(signature):
    model, endpoint, route = "fixture", "https://fixture.invalid", "route-v1"
    origin = {"route": route, "endpoint": endpoint, "model": model}
    blocks = [
        {"type": "thinking", "thinking": "native history", "signature": signature},
        {"type": "text", "text": "I will check."},
        {"type": "tool_use", "id": "toolu_lookup", "name": "lookup", "input": {"key": "count"}},
    ]
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        first = len(requests) == 1
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": model,
            "content": blocks if first else [{"type": "text", "text": "42"}],
            "stop_reason": "tool_use" if first else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 7, "output_tokens": 6, "cache_read_input_tokens": 40,
                      "cache_creation_input_tokens": 3},
        })

    initial = ModelRequest(parts=[UserPromptPart(content="Check count.")], instructions="Standing.")
    transport = httpx2.MockTransport(respond)
    async with AsyncAnthropic(api_key="fixture", base_url=endpoint, max_retries=0,
                              http_client=httpx2.AsyncClient(transport=transport)) as client:
        call = dict(model=model, max_tokens=2048, tools=[
            {"name": "lookup", "input_schema": {"type": "object"}},
        ], thinking={"type": "enabled", "budget_tokens": 1024})
        first = assemble_anthropic_messages([initial], **origin)
        result = await client.beta.messages.create(messages=first.messages, system=first.system, **call)
        reply = decode_anthropic_response(result, **origin)
        assert reply.finish_reason == "tool_call"
        assert reply.usage.input_tokens == 50
        history = decode_model_messages(encode_model_messages([initial, reply, ModelRequest(parts=[
            ToolReturnPart(tool_name="lookup", tool_call_id="toolu_lookup",
                           content=["42", BinaryContent(data=b"image-fixture", media_type="image/png")]),
        ])]))
        with pytest.raises(UserError, match="matching route"):
            assemble_anthropic_messages(history, **{**origin, "route": "route-v2"})
        with pytest.raises(UserError, match="missing its tool receipts"):
            assemble_anthropic_messages(history[:-1], **origin)
        continuation = assemble_anthropic_messages(history, **origin)
        result = await client.beta.messages.create(messages=continuation.messages, system=continuation.system, **call)
    assert result.content[0].text == "42"
    assert requests[1]["messages"][1] == {"role": "assistant", "content": blocks}
    receipt, = requests[1]["messages"][2]["content"]
    assert receipt["tool_use_id"] == "toolu_lookup"
    receipt_text, receipt_image = receipt["content"]
    assert receipt_text == {"type": "text", "text": "42"}
    assert receipt_image == {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": "aW1hZ2UtZml4dHVyZQ==",
    }}
    assert requests[1]["system"] == requests[0]["system"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("with_retry", [False, True])
@pytest.mark.parametrize("signature", ["", "fixture-signature"], ids=["unsigned", "signed-with-redaction"])
async def test_direct_model_executes_continuation_via_pydantic_agent(streaming, with_retry, signature, monkeypatch):
    from pydantic_ai import Agent
    from linktools.ai.model import _anthropic
    from .test_anthropic_thinking_replay import _stream

    model, endpoint = "fixture", "https://fixture.invalid"
    requests, invoked = [], []
    original = [
        {"type": "thinking", "thinking": "remember this", "signature": signature},
        {"type": "tool_use", "id": "toolu_first", "name": "lookup", "input": {}},
    ]
    if signature:
        original.insert(1, {"type": "redacted_thinking", "data": "fixture-opaque"})

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if with_retry and len(requests) == 1:
            return httpx2.Response(429, headers={"retry-after": "0"},
                                   json={"type": "error", "error": {"type": "rate_limit_error", "message": "fixture"}})
        first = len(requests) == (2 if with_retry else 1)
        blocks = original if first else [{"type": "text", "text": "42"}]
        stop = "tool_use" if first else "end_turn"
        if streaming:
            return _stream(model, blocks, stop)
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": model,
            "content": blocks, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 6, "output_tokens": 7},
        })

    clients = []
    def client(**kwargs):
        value = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(value)
        return value
    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", client)
    model_binding = _anthropic._AnthropicModelBinding(
        model=model, base_url=endpoint, api_key="fixture", max_retries=int(with_retry), retry_delay=0,
        model_settings={"anthropic_thinking": {"type": "enabled", "budget_tokens": 1024},
                        "anthropic_unsigned_thinking_route": "fixture-v1"},
    )
    agent = Agent(model_binding.materialize(), instructions="Standing instructions.")

    @agent.tool_plain
    def lookup() -> str:
        """Read the count."""
        invoked.append("lookup")
        return "42"

    try:
        if streaming:
            async with agent.run_stream("Get the count.") as result:
                assert await result.get_output() == "42"
        else:
            result = await agent.run("Get the count.")
            assert result.output == "42"
    finally:
        for item in clients:
            await item.aclose()
    assert invoked == ["lookup"]
    if with_retry:
        assert requests[0] == requests[1]
        requests = requests[1:]
    assert len(requests) == 2
    assert requests[1]["messages"][1] == {"role": "assistant", "content": original}
    assert requests[1]["messages"][2]["content"][0]["tool_use_id"] == "toolu_first"
    assert requests[1]["system"] == requests[0]["system"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("with_correction", [False, True])
async def test_direct_model_terminal_tool_preserves_output_schema(streaming, with_correction, monkeypatch):
    from pydantic import BaseModel
    from pydantic_ai import Agent, AgentRunResultEvent, ToolOutput
    from linktools.ai.model import _anthropic
    from .test_anthropic_thinking_replay import _stream

    class Answer(BaseModel):
        count: int

    calls = []
    clients = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        tool, = body["tools"]
        assert tool["name"] == "answer" and tool["input_schema"]["properties"]["count"]["type"] == "integer"
        if len(calls) > 1:
            result, = body["messages"][-1]["content"]
            assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_answer"
            assert result["is_error"] is True
        blocks = [{"type": "tool_use", "id": "toolu_answer", "name": "answer",
                   "input": {"count": "wrong" if with_correction and len(calls) == 1 else 42}}]
        if streaming:
            return _stream("fixture", blocks, "tool_use")
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": "fixture",
            "content": blocks, "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 6, "output_tokens": 7},
        })

    def client(**kwargs):
        value = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(value)
        return value
    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", client)
    agent = Agent(_anthropic._AnthropicModelBinding(
        model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
        model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
    ).materialize(), output_type=ToolOutput(Answer, name="answer"))
    try:
        if streaming:
            async with agent.run_stream_events("Return the count.") as stream:
                results = [event.result async for event in stream if isinstance(event, AgentRunResultEvent)]
            result, = results
            assert result.output.count == 42
        else:
            assert (await agent.run("Return the count.")).output.count == 42
    finally:
        for item in clients:
            await item.aclose()
    assert len(calls) == (2 if with_correction else 1)


@pytest.mark.asyncio
async def test_direct_counting_honors_native_compaction_and_existing_route_history(monkeypatch):
    from pydantic_ai.messages import CompactionPart, ModelResponse, SystemPromptPart, ThinkingPart, ToolCallPart
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.tools import ToolDefinition
    from linktools.ai.model import _anthropic

    url, model, route = "https://fixture.invalid", "fixture", "route-v1"
    requests = []
    clients = []

    def respond(request):
        assert request.url.path.endswith("/count_tokens")
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={"input_tokens": 42})

    def client(**kwargs):
        value = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(value)
        return value

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", client)
    direct = _anthropic._AnthropicModelBinding(
        model=model, base_url=url, api_key="fixture", max_retries=0,
        model_settings={"anthropic_unsigned_thinking_route": route},
    ).materialize()
    history = [
        ModelRequest(parts=[SystemPromptPart(content="Standing."), UserPromptPart(content="old user")]),
        ModelResponse(parts=[ThinkingPart(content="foreign old reasoning", signature="",
                                          provider_name="anthropic")], provider_name="anthropic"),
        ModelResponse(parts=[CompactionPart(content="summary", provider_name="anthropic")],
                      model_name=model, provider_name="anthropic", provider_url=url,
                      provider_details={"linktools.anthropic_route": [route, model]}),
        ModelRequest(parts=[UserPromptPart(content="continue")]),
        ModelResponse(parts=[
            ThinkingPart(content="remaining reasoning", signature="", provider_name="anthropic"),
            ToolCallPart(tool_name="lookup", tool_call_id="toolu_live", args={}),
        ], model_name=model, provider_name="anthropic", provider_url=url,
            provider_details={"linktools.anthropic_route": [route, model]}),
        ModelRequest(parts=[ToolReturnPart(tool_name="lookup", tool_call_id="toolu_live", content="42")]),
    ]
    params = ModelRequestParameters(function_tools=[
        ToolDefinition(name="lookup", parameters_json_schema={"type": "object"}),
    ])
    try:
        assert (await direct.count_tokens(history, None, params)).input_tokens == 42
    finally:
        for item in clients:
            await item.aclose()
    payload, = requests
    assert payload["system"] == [{"type": "text", "text": "Standing."}]
    assert payload["messages"][0] == {"role": "assistant", "content": [{"type": "compaction", "content": "summary"}]}
    assert "foreign old reasoning" not in json.dumps(payload)
    assert payload["messages"][-2]["content"][0] == {
        "type": "thinking", "thinking": "remaining reasoning", "signature": "",
    }


@pytest.mark.asyncio
async def test_direct_stream_retains_gateway_compaction_block(monkeypatch):
    from pydantic_ai.messages import CompactionPart
    from pydantic_ai.models import ModelRequestParameters
    from linktools.ai.model import _anthropic
    from .test_anthropic_thinking_replay import _stream

    requests, clients = [], []
    summary = {"type": "compaction", "content": "Retain only this summary.",
               "encrypted_content": "fixture-opaque", "signature": "fixture-signature"}

    def respond(request):
        requests.append(json.loads(request.content))
        if request.url.path.endswith("/count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 4})
        return _stream("fixture", [summary, {"type": "text", "text": "done"}], "end_turn")

    def client(**kwargs):
        value = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(value)
        return value

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", client)
    model = _anthropic._AnthropicModelBinding(
        model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
        model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
    ).materialize()
    params = ModelRequestParameters()
    initial = ModelRequest(parts=[UserPromptPart(content="old raw history")], instructions="Standing.")
    try:
        async with model.request_stream([initial], None, params) as stream:
            async for _ in stream:
                pass
            reply = stream.get()
        first, second = reply.parts
        assert isinstance(first, CompactionPart)
        assert first.content == summary["content"] and second.content == "done"
        persisted = decode_model_messages(encode_model_messages([initial, reply]))
        await model.count_tokens([*persisted, ModelRequest(parts=[UserPromptPart(content="continue")])], None, params)
    finally:
        for client in clients:
            await client.aclose()
    assert requests[-1]["messages"][0]["content"] == [summary, {"type": "text", "text": "done"}]
    assert requests[-1]["system"] == [{"type": "text", "text": "Standing."}]
    assert "old raw history" not in json.dumps(requests[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["request", "stream", "count"])
async def test_direct_adapter_honors_model_request_guard(entry, monkeypatch):
    from pydantic_ai.models import ModelRequestParameters, override_allow_model_requests
    from linktools.ai.model import _anthropic
    from .test_anthropic_thinking_replay import _stream

    hits = []
    def respond(request):
        hits.append(request.url.path)
        if entry == "count":
            return httpx2.Response(200, json={"input_tokens": 4})
        if entry == "stream":
            return _stream("fixture", [{"type": "text", "text": "ok"}], "end_turn")
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": "fixture",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 2, "output_tokens": 1},
        })

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **_: client)
        model = _anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
        ).materialize()
        args = ([ModelRequest(parts=[UserPromptPart(content="Hello")])], None, ModelRequestParameters())
        with override_allow_model_requests(False), pytest.raises(RuntimeError, match="Model requests are not allowed"):
            if entry == "stream":
                async with model.request_stream(*args) as stream:
                    async for _ in stream:
                        pass
            elif entry == "request":
                await model.request(*args)
            else:
                await model.count_tokens(*args)
    assert hits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("instructions", [None, [], ["Current one.", "Current two."]])
async def test_direct_adapter_uses_current_instruction_parts(monkeypatch, instructions):
    from pydantic_ai.models import InstructionPart, ModelRequestParameters
    from linktools.ai.model import _anthropic

    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={"input_tokens": 4})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **_: client)
        model = _anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
        ).materialize()
        params = ModelRequestParameters(instruction_parts=None if instructions is None else [
            InstructionPart(content=text) for text in instructions
        ])
        await model.count_tokens(
            [ModelRequest(parts=[UserPromptPart(content="Hello")], instructions="Historical.")], None, params,
        )
    expected = ["Historical."] if instructions is None else instructions
    assert requests[0].get("system", []) == [{"type": "text", "text": text} for text in expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking", [False, "medium"])
async def test_direct_adapter_requires_explicit_native_thinking_if_requested(monkeypatch, thinking):
    from pydantic_ai.models import ModelRequestParameters
    from linktools.ai.model import _anthropic

    hits = []
    def respond(request):
        hits.append(request.url.path)
        return httpx2.Response(200, json={"input_tokens": 4})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **_: client)
        model = _anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
        ).materialize()
        with pytest.raises(UserError, match="configure anthropic_thinking"):
            await model.count_tokens(
                [ModelRequest(parts=[UserPromptPart(content="Hello")])], {"thinking": thinking}, ModelRequestParameters(),
            )
    assert hits == []


@pytest.mark.asyncio
async def test_direct_token_count_passes_allowed_request_extensions(monkeypatch):
    from pydantic_ai.models import ModelRequestParameters
    from linktools.ai.model import _anthropic

    requests = []
    def respond(request):
        requests.append(json.loads(request.content))
        if request.url.path.endswith("/count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 4})
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": "fixture",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 4, "output_tokens": 1},
        })

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **_: client)
        model = _anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1",
                            "anthropic_cache_instructions": True},
        ).materialize()
        args = ([ModelRequest(parts=[UserPromptPart(content="Hello")], instructions="Standing")],
                {"extra_body": {"speed": "fast"}}, ModelRequestParameters())
        assert (await model.count_tokens(*args)).input_tokens == 4
        assert (await model.request(*args)).usage.input_tokens == 4
    counted, dispatched = requests
    assert counted == {key: value for key, value in dispatched.items() if key != "max_tokens"}
    assert counted["speed"] == "fast"
    assert counted["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_event", [True, False], ids=["complete", "eof-before-message-stop"])
async def test_unsigned_thinking_replay_requires_a_terminal_provider_event(terminal_event, monkeypatch):
    from contextlib import nullcontext

    from pydantic_ai.exceptions import ModelAPIError

    from pydantic_ai.models import ModelRequestParameters
    from linktools.ai.model import _anthropic
    from .test_anthropic_thinking_replay import _stream

    observed = []
    thinking = {"type": "thinking", "thinking": "Read the saved count.", "signature": ""}
    tool = {"type": "tool_use", "id": "toolu_read", "name": "lookup", "input": {}}

    def respond(request):
        observed.append(json.loads(request.content))
        if len(observed) > 1:
            return httpx2.Response(200, json={"input_tokens": 10})
        stream = _stream("fixture", [thinking, tool], "tool_use")
        if terminal_event:
            return stream
        unfinished, _, _ = stream.content.rpartition(b"event: message_stop\n")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=unfinished)

    initial = ModelRequest(parts=[UserPromptPart(content="Check count.")])
    receipt = ModelRequest(parts=[ToolReturnPart(tool_name="lookup", tool_call_id="toolu_read", content="42")])
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **_: client)
        model = _anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
        ).materialize()
        params = ModelRequestParameters()
        async with model.request_stream([initial], None, params) as stream:
            with (nullcontext() if terminal_event else pytest.raises(ModelAPIError, match="ended before message_stop")):
                async for _ in stream:
                    pass
            reply = stream.get()
        history = decode_model_messages(encode_model_messages([initial, reply, receipt]))
        if terminal_event:
            assert reply.state == "complete"
            await model.count_tokens(history, None, params)
            assert observed[-1]["messages"][1]["content"] == [thinking, tool]
        else:
            assert reply.state == "incomplete"
            assert reply.parts[0].signature == ""
            with pytest.raises(UserError, match="matching route provenance"):
                await model.count_tokens(history, None, params)
    assert len(observed) == (2 if terminal_event else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(("stop_reason", "expected"), [
    ("model_context_window_exceeded", "length"), ("compaction", "stop"),
])
async def test_direct_model_preserves_native_finish_reason(streaming, stop_reason, expected, monkeypatch):
    from pydantic_ai.models import ModelRequestParameters

    from linktools.ai.model import _anthropic

    from .test_anthropic_thinking_replay import _stream

    blocks = [{"type": "text", "text": "partial answer"}]
    if stop_reason == "compaction":
        blocks.insert(0, {"type": "compaction", "content": "summary"})

    def respond(request):
        if streaming:
            return _stream("fixture", blocks, stop_reason)
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": "fixture",
            "content": blocks, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 6, "output_tokens": 7},
        })

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs: client)
        model = _anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
        ).materialize()
        messages = [ModelRequest(parts=[UserPromptPart(content="Continue.")])]
        parameters = ModelRequestParameters()
        if streaming:
            async with model.request_stream(messages, None, parameters) as response:
                async for _ in response:
                    pass
                reply = response.get()
        else:
            reply = await model.request(messages, None, parameters)
    assert reply.finish_reason == expected
    assert reply.provider_details["finish_reason"] == stop_reason


@pytest.mark.asyncio
async def test_direct_agent_does_not_execute_tool_after_incomplete_stream(monkeypatch):
    from pydantic_ai import Agent
    from pydantic_ai.exceptions import ModelAPIError

    from linktools.ai.model import _anthropic

    from .test_anthropic_thinking_replay import _stream

    requests, effects = [], []

    def respond(request):
        requests.append(request)
        assert len(requests) == 1
        stream = _stream("fixture", [
            {"type": "thinking", "thinking": "Read the count.", "signature": ""},
            {"type": "tool_use", "id": "toolu_read", "name": "lookup", "input": {}},
        ], "tool_use")
        unfinished, _, _ = stream.content.rpartition(b"event: message_stop\n")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=unfinished)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as client:
        monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **_: client)
        agent = Agent(_anthropic._AnthropicModelBinding(
            model="fixture", base_url="https://fixture.invalid", api_key="fixture", max_retries=0,
            model_settings={"anthropic_unsigned_thinking_route": "fixture-v1"},
        ).materialize())

        @agent.tool_plain
        def lookup() -> str:
            effects.append("lookup")
            return "42"

        with pytest.raises(ModelAPIError, match="ended before message_stop") as failure:
            async with agent.run_stream_events("Check count.") as events:
                async for _ in events:
                    pass
        assert failure.value.in_stream
    assert effects == []
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_direct_anthropic_retains_cache_ttl_and_thinking_usage(streaming):
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from linktools.ai.model._anthropic_direct import DirectAnthropicModel

    from .test_anthropic_thinking_replay import _stream

    model_name = "fixture"
    blocks = [{"type": "text", "text": "done"}]
    start_usage = {
        "input_tokens": 7, "output_tokens": 0, "cache_read_input_tokens": 40,
        "cache_creation_input_tokens": 13,
        "cache_creation": {"ephemeral_5m_input_tokens": 4, "ephemeral_1h_input_tokens": 9},
    }
    final_usage = {"output_tokens": 12, "output_tokens_details": {"thinking_tokens": 8}}

    def respond(request):
        if streaming:
            return _stream(model_name, blocks, "end_turn", start_usage=start_usage, final_usage=final_usage)
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": model_name,
            "content": blocks, "stop_reason": "end_turn", "stop_sequence": None,
            "usage": start_usage | final_usage,
        })

    async with AsyncAnthropic(
        api_key="fixture", base_url="https://fixture.invalid", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        model = DirectAnthropicModel(model_name, route="fixture", provider=AnthropicProvider(anthropic_client=client))
        args = ([ModelRequest(parts=[UserPromptPart(content="Check.")])], None, ModelRequestParameters())
        if streaming:
            async with model.request_stream(*args) as stream:
                async for _ in stream:
                    pass
                reply = stream.get()
        else:
            reply = await model.request(*args)

    for response in (reply, decode_model_messages(encode_model_messages([reply]))[0]):
        usage = response.usage
        assert (usage.input_tokens, usage.output_tokens) == (60, 12)
        assert (usage.cache_read_tokens, usage.cache_write_tokens) == (40, 13)
        assert (usage.cache_write_1h_tokens, usage.output_reasoning_tokens) == (9, 8)
