import json

import httpx2
import pytest

from linktools.ai.capability import SessionCapability
from linktools.ai.core import ExecutionStatus, TenantAuthorizationPolicy
from linktools.ai.model import create_model_binding
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from .test_model_protocols import model_binding, response, stream_events


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_gateway_tool_history_after_runtime_reopen(monkeypatch, tmp_path, changed):
    initial = response("anthropic", tool=True)
    events = [
        {"type": "message_start", "message": {**initial, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "thinking", "thinking": "retained unsigned", "signature": ""}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": initial["content"][-1]},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
         "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    ]
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        payload = (b"".join(("event: " + e["type"] + "\ndata: " + json.dumps(e) + "\n\n").encode() for e in events)
                   if len(bodies) == 1 else b"".join(stream_events("anthropic")))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

    profile = {"anthropic_replay_unsigned_thinking": True}
    model, _ = model_binding(monkeypatch, "anthropic", "claude-opus-4-5", handler, profile=profile)
    other_model = create_model_binding(api="anthropic", model="claude-opus-4-5", api_key="fixture-key",
                                       base_url="https://another.invalid/v1", profile=profile,
                                       settings={"max_tokens":128})

    async def lookup(key: int) -> str:
        return f"found {key}"

    def features(binding):
        f = RuntimeFeatures("app")
        f.model("default", binding)
        f.tool(lookup, effect_policy="none")
        f.agent("agent", model="default", allow_tools=("lookup",))
        f.capability(SessionCapability(checkpoints=True), scope="runtime")
        return f

    storage = PersistenceStorage.from_root(tmp_path / "state", exclusive_writer=True)
    class Policy(TenantAuthorizationPolicy):
        pass
    policy = Policy()
    async with (
        Persistence.open("default", storage=storage) as persist,
        Runtime.open(persistence=persist, features=features(model), authorization=policy) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        turn = await runtime.sessions.start_turn("session", "find", agent="agent", principal=principal,
                                                  idempotency_key="first", thinking=False)
        result = await turn.wait_final(timeout_seconds=15)
        assert result.status is ExecutionStatus.SUCCEEDED, result
    assert len(bodies) == 2
    async with (
        Persistence.open("default", storage=storage) as persist,
        Runtime.open(persistence=persist, features=features(other_model if changed else model),
                     authorization=policy) as runtime,
    ):
        turn = await runtime.sessions.start_turn("session", "again", agent="agent", principal=principal,
                                                  idempotency_key="second", thinking=False)
        result = await turn.wait_final(timeout_seconds=15)
        assert result.status is ExecutionStatus.SUCCEEDED, result
    assert len(bodies) == 3
    for body, expects_native in ((bodies[1], True), (bodies[2], not changed)):
        blocks = [(m["role"], b) for m in body["messages"] for b in m["content"]]
        assert [(role, b["thinking"]) for role,b in blocks if b["type"] == "thinking"] == (
            [("assistant", "retained unsigned")] if expects_native else [])
        assert [(role,b["id"]) for role,b in blocks if b["type"] == "tool_use"] == [("assistant", "call-1")]
        assert [(role,b["tool_use_id"]) for role,b in blocks if b["type"] == "tool_result"] == [("user", "call-1")]
        assert "linktools-unsigned-thinking:" not in json.dumps(body)
