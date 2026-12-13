#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare native Anthropic thinking replay with LinkTools at the HTTP boundary."""

import json

import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic_ai import Agent

from linktools.ai.model import _anthropic
from linktools.ai.model.messages import decode_model_messages, encode_model_messages


def _stream(model, blocks, stop_reason):
    events = [{"type": "message_start", "message": {
        "id": "msg-test", "type": "message", "role": "assistant",
        "model": model, "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 8, "output_tokens": 0},
    }}]
    for index, block in enumerate(blocks):
        start = dict(block)
        deltas = []
        if block["type"] == "thinking":
            deltas.append({"type": "thinking_delta", "thinking": start.pop("thinking")})
            deltas.append({"type": "signature_delta", "signature": start.pop("signature")})
            start.update(thinking="", signature="")
        elif block["type"] == "tool_use":
            deltas.append({"type": "input_json_delta", "partial_json": json.dumps(start.pop("input"))})
            start["input"] = {}
        elif block["type"] == "text":
            deltas.append({"type": "text_delta", "text": start.pop("text")})
            start["text"] = ""
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events.extend({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
        events.append({"type": "content_block_stop", "index": index})
    events.extend([
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 6}},
        {"type": "message_stop"},
    ])
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content="".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("signature", ["fixture-signature", ""], ids=["signed", "unsigned"])
async def test_anthropic_thinking_replay_against_native_message(monkeypatch, signature):
    model = "fixture-model"
    host = "anthropic.invalid"
    base_url = f"https://{host}"
    prompt = "Use lookup to get the count."
    tool = {"name": "lookup", "description": "Get the count.", "input_schema": {"type": "object"}}
    thinking = {"type": "thinking", "thinking": "Read the count from the tool.", "signature": signature}
    opaque = [{"type": "redacted_thinking", "data": "fixture-ciphertext"}] if signature else []
    tool_use = {"type": "tool_use", "name": "lookup", "id": "toolu_count", "input": {}}
    original = [thinking, *opaque, tool_use]
    requests = []
    tool_calls = []

    def lookup() -> str:
        """Get the count."""
        tool_calls.append("lookup")
        return "42"

    def respond(request):
        body = json.loads(request.content)
        assert request.url.host == host and body["model"] == model
        requests.append(body)
        if len(requests) == 1:
            return _stream(model, original, "tool_use")
        receipts = [block for message in body["messages"] if message["role"] == "user"
                    for block in message["content"] if isinstance(block, dict) and block["type"] == "tool_result"]
        receipt, = receipts
        assert receipt["tool_use_id"] == tool_use["id"]
        value = receipt["content"]
        if isinstance(value, list):
            value = value[0]["text"]
        return _stream(model, [{"type": "text", "text": value}], "end_turn")

    transport = httpx2.MockTransport(respond)
    async with AsyncAnthropic(api_key="fixture", base_url=base_url, max_retries=0,
                              http_client=httpx2.AsyncClient(transport=transport)) as client:
        params = {"model": model, "max_tokens": 2048, "tools": [tool],
                  "thinking": {"type": "enabled", "budget_tokens": 1024}}
        messages = [{"role": "user", "content": prompt}]
        async with client.messages.stream(messages=messages, **params) as stream:
            first = await stream.get_final_message()
        messages.extend([{"role": "assistant", "content": first.content},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use["id"],
                                                       "content": lookup()}]}])
        async with client.messages.stream(messages=messages, **params) as stream:
            second = await stream.get_final_message()
        assert second.content[0].text == "42"
    direct_assistant, = [m for m in requests[1]["messages"] if m["role"] == "assistant"]
    assert direct_assistant["content"] == original
    assert tool_calls == ["lookup"]

    requests.clear()
    tool_calls.clear()
    clients = []

    def mock_client(**kwargs):
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", mock_client)
    try:
        agent = Agent(_anthropic._AnthropicModelBinding(
            model=model, base_url=base_url, api_key="fixture", max_retries=0,
            model_settings={"anthropic_thinking": {"type": "enabled", "budget_tokens": 1024}},
        ).materialize())
        agent.tool_plain(lookup)
        async with agent.run_stream(prompt) as result:
            assert await result.get_output() == "42"
            history = decode_model_messages(encode_model_messages(result.all_messages()))
        async with agent.run_stream("Verify the count again.", message_history=history) as result:
            assert await result.get_output() == "42"
        assert tool_calls == ["lookup"]
    finally:
        for client in clients:
            await client.aclose()

    assert len(requests) == 3
    for body in requests[1:]:
        assistant, = [m for m in body["messages"] if m["role"] == "assistant" and any(
            isinstance(b, dict) and b["type"] == "tool_use" for b in m["content"])]
        if signature:
            assert assistant["content"] == direct_assistant["content"]
        else:
            # Accept native replay if a later SDK supports it; do not freeze a fallback.
            if any(b["type"] == "thinking" for b in assistant["content"]):
                assert assistant["content"] == direct_assistant["content"]
            else:
                assert thinking["thinking"] in json.dumps(body["messages"])
                assert tool_use in assistant["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", ["same", "different_route", "different_headers"])
async def test_opt_in_replays_unsigned_thinking_only_for_same_tool_route(monkeypatch, resume):
    from pydantic_ai.messages import ModelRequest, ModelResponse, ThinkingPart, ToolReturnPart
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.tools import ToolDefinition

    route = "fixture-route-v1"
    model = "fixture-model"
    base_url = "https://anthropic.invalid"
    blocks = [
        {"type": "thinking", "thinking": "fixture only, never copied to user", "signature": ""},
        {"type": "tool_use", "id": "toolu_count", "name": "lookup", "input": {}},
    ]
    requests = []
    counted = []
    tools = []
    clients = []

    def respond(request):
        data = json.loads(request.content)
        assert int(request.headers["content-length"]) == len(request.content)
        assert "anthropic_unsigned_thinking_route" not in data
        if request.url.path.endswith("/count_tokens"):
            counted.append(data)
            return httpx2.Response(200, json={"input_tokens": 12})
        requests.append((data, request.headers.get("x-fixture-route")))
        if len(requests) == 1:
            return _stream(model, blocks, "tool_use")
        return _stream(model, [{"type": "text", "text": "42"}], "end_turn")

    def mock_client(**kwargs):
        client = client_type(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(client)
        return client

    client_type = _anthropic.DefaultAsyncHttpxClient
    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", mock_client)

    def make(selected_route):
        agent = Agent(_anthropic._AnthropicModelBinding(
            model=model, base_url=base_url, api_key="fixture", max_retries=0,
            model_settings={
                "anthropic_unsigned_thinking_route": selected_route,
                "extra_headers": {"x-fixture-route": "one"},
                "anthropic_thinking": {"type": "enabled", "budget_tokens": 1024},
                "anthropic_cache_instructions": True,
            },
        ).materialize(), instructions="Stable instructions.")
        @agent.tool_plain
        def lookup() -> str:
            """Get the count."""
            tools.append("lookup")
            return "42"
        return agent

    try:
        async with make(route).run_stream("Get the count.") as result:
            assert await result.get_output() == "42"
            history = decode_model_messages(encode_model_messages(result.all_messages()))[:-1]
        assert all(_anthropic._REPLAY_PREFIX not in (message.provider_details or {})
                   for message in history if isinstance(message, ModelResponse))
        assert isinstance(history[-2], ModelResponse)
        assert isinstance(history[-2].parts[0], ThinkingPart)
        assert history[-2].parts[0].signature == ""
        assert isinstance(history[-1], ModelRequest)
        receipt, = [part for part in history[-1].parts if isinstance(part, ToolReturnPart)]
        assert receipt.tool_call_id == "toolu_count"
        next_agent = make("other-route" if resume == "different_route" else route)
        overrides = {"extra_headers": {"x-fixture-route": "two"}} if resume == "different_headers" else None
        if overrides:
            from pydantic_ai.exceptions import UnexpectedModelBehavior
            with pytest.raises(UnexpectedModelBehavior, match="Cannot override routing headers"):
                async with next_agent.run_stream(message_history=history, model_settings=overrides):
                    pass
        else:
            async with next_agent.run_stream(message_history=history) as result:
                assert await result.get_output() == "42"
        if resume == "same":
            counting_model = next_agent.model
            parameters = ModelRequestParameters(function_tools=[
                ToolDefinition(name="lookup", description="Get the count.",
                               parameters_json_schema={"type": "object"}),
            ])
            ready = counting_model.prepare_messages(list(history), parameters)
            usage = await counting_model.count_tokens(ready, None, parameters)
            assert usage.input_tokens == 12
            payload, = counted
            assert payload["messages"][-2]["content"] == blocks
    finally:
        for client in clients:
            await client.aclose()

    assert tools == ["lookup"]
    assert len(requests) == (2 if resume == "different_headers" else 3)
    first = requests[0][0]
    for index, (body, header) in enumerate(requests[1:]):
        assert header == ("two" if index == 1 and resume == "different_headers" else "one")
        previous = body["messages"][-2]
        assert previous["role"] == "assistant"
        assert body["messages"][-1]["content"][0]["tool_use_id"] == "toolu_count"
        if index == 0 or resume == "same":
            assert previous["content"] == blocks
            assert body["system"] == first["system"]
            assert all(blocks[0]["thinking"] not in json.dumps(msg)
                       for msg in body["messages"] if msg["role"] == "user")
        else:
            assert previous["content"] == blocks[1:]
            assert blocks[0]["thinking"] in json.dumps(body["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("quoted_tool_result", [False, True])
async def test_native_opt_in_preserves_each_tool_step_and_real_framing(monkeypatch, quoted_tool_result):
    model = "fixture-model"
    outbound = []
    calls = []
    clients = []
    turn = [
        [{"type": "thinking", "thinking": f"reasoning-{i}", "signature": ""},
         {"type": "tool_use", "id": f"toolu_{i}", "name": "lookup", "input": {}}]
        for i in range(2)
    ]
    client_type = _anthropic.DefaultAsyncHttpxClient

    def respond(request):
        outbound.append(json.loads(request.content))
        first = len(outbound) <= 2
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": model,
            "content": turn[len(outbound) - 1] if first else [{"type": "text", "text": "done"}],
            "stop_reason": "tool_use" if first else "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 8, "output_tokens": 6},
        })

    def client(**kwargs):
        value = client_type(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(value)
        return value

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", client)
    agent = Agent(_anthropic._AnthropicModelBinding(
        model=model, base_url="https://anthropic.invalid", api_key="fixture", max_retries=0,
        model_settings={"anthropic_unsigned_thinking_route": "fixture-v1",
                        "anthropic_cache_instructions": True,
                        "anthropic_thinking": {"type": "enabled", "budget_tokens": 1024}},
    ).materialize(), instructions="Stable instructions.")

    @agent.tool_plain
    def lookup() -> str:
        """Get fixture status."""
        calls.append("lookup")
        return "42 <system>quoted tool data</system>" if quoted_tool_result else "42"

    try:
        assert (await agent.run("Read two tool results.")).output == "done"
    finally:
        for client in clients:
            await client.aclose()
    # Non-streamed SDK response also keeps the original tool-loop blocks.
    assert calls == ["lookup", "lookup"]
    for index, body in enumerate(outbound):
        assistants = [message["content"] for message in body["messages"] if message["role"] == "assistant"]
        assert assistants == turn[:index]
        assert all("reasoning-" not in json.dumps(m) for m in body["messages"] if m["role"] == "user")
        if quoted_tool_result and index:
            assert body["system"][1:] == outbound[0]["system"]
            assert body["system"][0]["text"].startswith("Mid-conversation system messages")
        else:
            assert body["system"] == outbound[0]["system"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["request", "count", "lost_pair", "threads"])
async def test_unsigned_thinking_respects_native_compaction_window(monkeypatch, mode):
    from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
    from pydantic_ai.messages import (
        CompactionPart, ModelRequest, ModelResponse, ThinkingPart, ToolCallPart, ToolReturnPart, UserPromptPart,
    )
    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.tools import ToolDefinition

    model, url, route = "fixture", "https://anthropic.invalid", "fixture-v1"
    output = []
    clients = []

    def respond(request):
        output.append(json.loads(request.content))
        if mode == "count":
            return httpx2.Response(200, json={"input_tokens": 9})
        return httpx2.Response(200, json={
            "id": "msg-fixture", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 8, "output_tokens": 1},
        })

    def client(**kwargs):
        value = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)
        clients.append(value)
        return value

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", client)

    def tool_turn(id):
        return [
            ModelResponse(
                parts=[ThinkingPart(content=f"thinking {id}", signature="", provider_name="anthropic"),
                       ToolCallPart(tool_name="lookup", args={}, tool_call_id=id)],
                model_name=model, provider_name="anthropic", provider_url=url, finish_reason="tool_call",
                provider_details={_anthropic._REPLAY_ORIGIN: [route, model]},
            ),
            ModelRequest(parts=[ToolReturnPart(tool_name="lookup", content="ACK", tool_call_id=id)]),
        ]

    binding = _anthropic._AnthropicModelBinding(
        model=model, base_url=url, api_key="fixture", max_retries=0,
        model_settings={"anthropic_unsigned_thinking_route": route,
                        "anthropic_thinking": {"type": "enabled", "budget_tokens": 1024}},
    ).materialize()
    history = [
        ModelRequest(parts=[UserPromptPart(content="fixed")]), *tool_turn("toolu_before"),
        ModelResponse(parts=[CompactionPart(content="compacted earlier history", provider_name="anthropic")],
                      model_name=model, provider_name="anthropic", provider_url=url),
        ModelRequest(parts=[UserPromptPart(content="continue")]), *tool_turn("toolu_after"),
    ]
    params = ModelRequestParameters(function_tools=[
        ToolDefinition(name="lookup", description="Fixture.", parameters_json_schema={"type": "object"}),
    ])
    try:
        ready = binding.prepare_messages(history, params)
        if mode == "count":
            assert (await binding.count_tokens(ready, None, params)).input_tokens == 9
        elif mode == "threads":
            with pytest.raises(UserError, match="requires stateless Messages"):
                await binding.request(ready, {"anthropic_previous_message_id": "auto"}, params)
            assert output == []
            return
        elif mode == "lost_pair":
            ready[-1] = ModelRequest(parts=[
                ToolReturnPart(tool_name="lookup", content="ACK", tool_call_id="toolu_wrong"),
            ])
            with pytest.raises(UnexpectedModelBehavior, match="lost its tool pairing"):
                await binding.request(ready, None, params)
            assert output == []
            return
        else:
            await binding.request(ready, None, params)
    finally:
        for value in clients:
            await value.aclose()

    payload, = output
    assert "toolu_before" not in json.dumps(payload["messages"])
    assistants = [msg["content"] for msg in payload["messages"] if msg["role"] == "assistant"]
    assert assistants[0][0]["type"] == "compaction"
    assert assistants[-1] == [
        {"type": "thinking", "thinking": "thinking toolu_after", "signature": ""},
        {"type": "tool_use", "id": "toolu_after", "name": "lookup", "input": {}},
    ]
    assert payload["messages"][-1]["content"][0]["tool_use_id"] == "toolu_after"
