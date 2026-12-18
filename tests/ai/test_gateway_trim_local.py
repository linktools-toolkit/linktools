#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anthropic compaction keeps only completed thinking from the current request binding."""

import json
from dataclasses import replace

import httpx2
import pytest
from pydantic_ai.messages import CompactionPart, ModelRequest, ModelResponse, ThinkingPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from .test_model_protocols import model_binding, response


@pytest.mark.asyncio
@pytest.mark.parametrize("known_origin", [True, False], ids=["request-owned", "unknown-history"])
async def test_gateway_unsigned_thinking_respects_sdk_history_compaction(monkeypatch, known_origin: bool):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        payload = response("anthropic")
        # Real gateway response parsing supplies request-binding provenance even
        # when the gateway reports a resolved model name.
        if len(sent) <= 2:
            thought = ("trimmed thought", "retained thought")[len(sent) - 1]
            payload["content"] = [{"type": "thinking", "thinking": thought}]
        return httpx2.Response(200, json=payload)

    name = "claude-sonnet-4-6"
    binding, _ = model_binding(monkeypatch, "anthropic", name, handler,
                               profile={"anthropic_replay_unsigned_thinking": True})
    async with binding.materialize() as model:
        before = ModelRequest(parts=[UserPromptPart("before")])
        after = ModelRequest(parts=[UserPromptPart("after summary")])
        discarded = await model.request([before], None, ModelRequestParameters())
        retained = await model.request([after], None, ModelRequestParameters())
        [thinking] = retained.parts
        assert isinstance(thinking, ThinkingPart) and thinking.content == "retained thought"
        assert retained.model_name != name
        if not known_origin:
            retained = replace(retained, metadata=None)
        messages = [
            before,
            discarded,
            ModelResponse(
                parts=[CompactionPart(content="sdk summary", provider_name="anthropic")],
                provider_name="anthropic",
                provider_url=str(model.base_url),
                model_name=name,
                finish_reason="stop",
            ),
            after,
            retained,
            ModelRequest(parts=[UserPromptPart("continue")]),
        ]
        await model.request(messages, None, ModelRequestParameters())
    assert len(sent) == 3
    wire_messages = sent[-1]["messages"]
    serialized = json.dumps(wire_messages)
    assert "trimmed thought" not in serialized and "linktools-unsigned-thinking:" not in serialized
    assert "sdk summary" in serialized and "retained thought" in serialized
    assert [b for m in wire_messages for b in m["content"] if b["type"] == "thinking"] == (
        [{"type": "thinking", "thinking": "retained thought"}] if known_origin else []
    )
    assert ("<assistant_thinking>" in serialized) is not known_origin
