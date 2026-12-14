import json

import httpx2
import pytest
from pydantic_ai.messages import CompactionPart, ModelRequest, ModelResponse, ThinkingPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from .test_model_protocols import model_binding, response


@pytest.mark.asyncio
async def test_gateway_unsigned_thinking_respects_sdk_history_compaction(monkeypatch):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=response("anthropic"))

    name = "claude-sonnet-4-6"
    binding, _ = model_binding(monkeypatch, "anthropic", name, handler,
                               profile={"anthropic_replay_unsigned_thinking": True})
    async with binding.materialize() as model:
        def assistant(*parts):
            return ModelResponse(parts=list(parts), provider_name="anthropic",
                                 provider_url=str(model.base_url), model_name=name, finish_reason="stop")

        messages = [
            ModelRequest(parts=[UserPromptPart("before")]),
            assistant(ThinkingPart("trimmed thought", provider_name="anthropic")),
            assistant(CompactionPart(content="sdk summary", provider_name="anthropic")),
            ModelRequest(parts=[UserPromptPart("after summary")]),
            assistant(ThinkingPart("retained thought", provider_name="anthropic")),
            ModelRequest(parts=[UserPromptPart("continue")]),
        ]
        await model.request(messages, None, ModelRequestParameters())
    assert len(sent) == 1
    serialized = json.dumps(sent[0])
    assert "trimmed thought" not in serialized and "linktools-unsigned-thinking:" not in serialized
    assert [b for m in sent[0]["messages"] for b in m["content"] if b["type"] == "thinking"] == [
        {"type": "thinking", "thinking": "retained thought", "signature": ""},
    ]
    assert "sdk summary" in serialized
