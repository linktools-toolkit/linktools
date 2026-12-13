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


def _stream(model, blocks, stop_reason, *, start_usage=None, final_usage=None):
    events = [{"type": "message_start", "message": {
        "id": "msg-test", "type": "message", "role": "assistant",
        "model": model, "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": start_usage or {"input_tokens": 8, "output_tokens": 0},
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
        elif block["type"] == "compaction":
            deltas.append({"type": "compaction_delta", "content": start.pop("content"),
                           "encrypted_content": start.pop("encrypted_content", None)})
            start["content"] = None
        elif block["type"] == "text":
            deltas.append({"type": "text_delta", "text": start.pop("text")})
            start["text"] = ""
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events.extend({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas)
        events.append({"type": "content_block_stop", "index": index})
    events.extend([
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": final_usage or {"output_tokens": 6}},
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

