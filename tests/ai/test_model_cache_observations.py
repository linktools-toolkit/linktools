#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cache measurements remain optional in metadata-only model history."""

import httpx2
import pytest

from linktools.ai.capability import TraceCapability
from linktools.ai.model import _anthropic, create_model_binding
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from .test_output_only_tool_policy import _sse


_READ = "cache_read_input_tokens"
_WRITE = "cache_creation_input_tokens"


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [None, (0, 0), (0, None), (100, 27)])
async def test_anthropic_final_counters_survive_metadata_only_history(monkeypatch, tmp_path, reported):
    read, write = reported or (None, None)
    counters = {field: value for field, value in ((_READ, read), (_WRITE, write)) if value is not None}
    events = [
        {"type": "message_start", "message": {
            "id": "msg-1", "type": "message", "role": "assistant", "model": "fixture",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 0},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "answer"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 3, **counters}},
        {"type": "message_stop"},
    ]
    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: _sse(events)), **kwargs))
    binding = create_model_binding(api="anthropic", model="fixture", base_url="https://offline.invalid/v1",
                                   api_key="synthetic", max_retries=0)
    features = RuntimeFeatures("cache-observation")
    features.model("default", binding)
    features.capability(TraceCapability())
    storage = PersistenceStorage.sqlite(tmp_path / "runtime.db")
    async with Persistence.open("cache-observation", storage=storage) as persistence:
        async with Runtime.open(persistence=persistence, features=features) as runtime:
            execution = await runtime.agents.get().start("synthetic")
            result = (await execution.wait(timeout_seconds=15)).result
            assert result.error_code is None, result
            execution_id, principal = execution.execution_id, runtime.default_principal
            live, = (await execution.model_interactions(include_content=False)).items

    async with Persistence.open("cache-observation", storage=storage) as persistence:
        async with Runtime.open(persistence=persistence, features=features) as runtime:
            replayed, = await runtime.history.read_model_interactions(
                execution_id, principal=principal, identities=((1, 1),),
                include_content=False, include_client_requests=True,
            )
    for item in (live, replayed):
        assert item.response is None
        assert (item.reported_cache_read_tokens, item.reported_cache_write_tokens) == (read, write)
        assert (item.usage.cache_read_tokens, item.usage.cache_write_tokens) == (read or 0, write or 0)
    request, = replayed.client_requests
    assert request.response.body is None


@pytest.mark.asyncio
async def test_skill_preload_prefix_is_stable_until_bound_content_changes(monkeypatch, tmp_path):
    import json

    from linktools.ai.asset import AssetKey, AssetStore, InMemoryAssetBackend
    from linktools.ai.capability import AssetCapability
    from linktools.ai.storage import StorageOverlay

    sent = []

    def gateway(request):
        sent.append(json.loads(request.content))
        return _sse([
            {"type": "message_start", "message": {
                "id": "msg-1", "type": "message", "role": "assistant", "model": "fixture",
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": 50, "output_tokens": 0},
            }},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "answer"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ])

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(gateway), **kwargs))
    binding = create_model_binding(api="anthropic", model="fixture", base_url="https://offline.invalid/v1",
                                   api_key="synthetic", max_retries=0)
    features = RuntimeFeatures("skill-prefix", workspace_factory=None)
    backend = InMemoryAssetBackend()
    store = AssetStore(StorageOverlay(backend, writer=backend))
    features.capability(AssetCapability(store))
    features.model("default", binding)
    features.agent("default", allow_tools=(), allow_skills=("guide",), preload_skills=("guide",))
    await store.initialize()
    declaration = AssetKey("skill", "guide/SKILL.md")
    await store.put(declaration, b"---\nname: guide\ndescription: Example.\n---\nPINNED_RULE_A")
    try:
        async with Persistence.open("skill-prefix", storage=PersistenceStorage.sqlite(tmp_path / "prefix.db")) as persistence:
            async with Runtime.open(persistence=persistence, features=features.borrow()) as runtime:
                agent = runtime.agents.get()
                await agent.run("synthetic input A", timeout_seconds=15)
                await agent.run("synthetic input B", timeout_seconds=15)
                await store.put(declaration, b"---\nname: guide\ndescription: Example.\n---\nPINNED_RULE_B")
                await agent.run("synthetic input B", timeout_seconds=15)
    finally:
        await store.close()

    first, same, changed = sent
    assert first["tools"] == same["tools"] == changed["tools"]
    assert first["system"] == same["system"]
    assert first["messages"] != same["messages"]
    assert same["messages"] == changed["messages"]
    system = json.dumps(first["system"])
    assert system.index("### Available skills") < system.index("[Begin preload skill:")
    assert "- `guide`" in system
    assert "(preloaded" not in system
    assert "Load them only to access their resources." not in system
    assert system.index("[Begin preload skill: guide]") < system.index("PINNED_RULE_A") < system.index("[End preload skill: guide]")
    assert "PINNED_RULE_A" in json.dumps(first["system"])
    assert "PINNED_RULE_A" not in json.dumps(changed["system"])
    assert "PINNED_RULE_B" in json.dumps(changed["system"])
