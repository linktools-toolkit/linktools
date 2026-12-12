#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify both thinking replay policies on the Anthropic HTTP stream boundary."""

import json

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ThinkingPart

from linktools.ai.model import _anthropic, create_model_binding
from linktools.ai.model.messages import decode_model_messages, encode_model_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("replay, signed, tagged", [
    (None, False, True),
    ("native_only", False, False),
    ("native_only", True, False),
])
async def test_anthropic_thinking_replay_keeps_tool_receipts_and_saved_history(monkeypatch, replay, signed, tagged):
    reasoning = "synthetic reasoning " * 1200
    signature = "synthetic-signature"
    requests = []
    effects = []

    def block(index, content, *deltas):
        return [
            {"type": "content_block_start", "index": index, "content_block": content},
            *({"type": "content_block_delta", "index": index, "delta": d} for d in deltas),
            {"type": "content_block_stop", "index": index},
        ]

    def respond(request):
        requests.append(json.loads(request.content))
        call = len(requests) == 1
        events = [{"type": "message_start", "message": {
            "id": f"message-{len(requests)}", "type": "message", "role": "assistant", "model": "fixture",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 0},
        }}]
        if call:
            signature_events = [{"type": "signature_delta", "signature": signature}] if signed else []
            events += block(0, {"type": "thinking", "thinking": "", "signature": ""},
                            {"type": "thinking_delta", "thinking": reasoning}, *signature_events)
            events += block(1, {"type": "tool_use", "id": "toolu_one", "name": "lookup", "input": {}},
                            {"type": "input_json_delta", "partial_json": "{}"})
        else:
            events += block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": "done"})
        events += [
            {"type": "message_delta", "delta": {"stop_reason": "tool_use" if call else "end_turn",
                                              "stop_sequence": None}, "usage": {"output_tokens": 4}},
            {"type": "message_stop"},
        ]
        stream = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=stream.encode())

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(respond), trust_env=False, **kwargs))
    settings = {"anthropic_thinking": {"type": "enabled", "budget_tokens": 2048}}
    if replay is not None:
        settings["anthropic_thinking_replay"] = replay
    binding = create_model_binding(api="anthropic", model="fixture", base_url="https://offline.invalid/v1",
                                   api_key="synthetic", max_retries=0, model_settings=settings)
    agent = Agent(binding.materialize())

    @agent.tool_plain
    def lookup() -> str:
        effects.append("lookup")
        return "synthetic tool receipt"

    async with agent.run_stream("call once") as result:
        assert await result.get_output() == "done"
        saved = decode_model_messages(encode_model_messages(result.all_messages()))
    recorded, = [part for message in saved for part in message.parts if isinstance(part, ThinkingPart)]
    assert recorded.content == reasoning and bool(recorded.signature) is signed

    async with agent.run_stream("follow-up", message_history=list(saved)) as result:
        assert await result.get_output() == "done"
    assert effects == ["lookup"] and len(requests) == 3
    for body in requests[1:]:
        assert "anthropic_thinking_replay" not in body
        sent_text = json.dumps(body)
        assert ("<assistant_thinking>" in sent_text) is tagged
        assert (reasoning in sent_text) is (tagged or signed)
        assistant, = [m for m in body["messages"] if
                      any(p["type"] == "tool_use" for p in m["content"])]
        assert assistant["role"] == "assistant"
        if signed:
            assert assistant["content"][0] == {"type": "thinking", "thinking": reasoning, "signature": signature}
        calls = [p for p in assistant["content"] if p["type"] == "tool_use"]
        receipts = [p for m in body["messages"] for p in m["content"] if p["type"] == "tool_result"]
        assert len(calls) == len(receipts) == 1
        assert calls[0]["id"] == receipts[0]["tool_use_id"] == "toolu_one"
        assert "synthetic tool receipt" in json.dumps(receipts[0])
