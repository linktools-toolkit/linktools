#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical SQL session turns use the existing skill and MCP tool boundaries."""

import json
from contextlib import asynccontextmanager

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.asset import AssetKey, AssetStore, InMemoryAssetBackend
from linktools.ai.capability import AssetCapability, SkillInput, SessionCapability
from linktools.ai.core import ExecutionStatus, TenantAuthorizationPolicy
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.storage import StorageOverlay

from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features


class _SessionHostPolicy(TenantAuthorizationPolicy):
    """Explicit policy for the isolated single-tenant test host."""


@asynccontextmanager
async def _open_runtime(tmp_path, features, *, checkpoints: bool = True):
    configure_execution(features, retain_history=True)
    async with Persistence.open("canonical-tools", storage=PersistenceStorage.from_root(tmp_path)) as state:
        features.capability(SessionCapability(checkpoints=checkpoints), scope="runtime")
        async with Runtime.open(persistence=state, features=features, authorization=_SessionHostPolicy()) as runtime:
            yield state, runtime


@pytest.mark.asyncio
async def test_native_session_loads_a_skill_and_persists_only_preload_reference(tmp_path):
    backend = InMemoryAssetBackend()
    assets = AssetStore(StorageOverlay(backend, writer=backend))
    await assets.initialize()
    rule = b"---\nname: guide\ndescription: Test guide\n---\nPINNED_RULE"
    try:
        key = AssetKey("skill", "guide/SKILL.md")
        await assets.put(key, rule)
        original, = await assets.resolve_versions((key,))

        async def model(messages, info):
            returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
            if not returns:
                loader = next(tool for tool in info.function_tools if tool.name == "load_skill")
                schema = loader.parameters_json_schema
                assert schema["required"] == ["id"]
                assert set(schema["properties"]) == {"id", "path"}
                assert "`id` from `list_skills`" in schema["properties"]["id"]["description"]
                path_description = schema["properties"]["path"]["description"]
                assert "Optional" in path_description and "resource list" in path_description
                assert "PINNED_RULE" in str((messages, info))
                await assets.put(key, rule.replace(b"PINNED_RULE", b"CHANGED_RULE"))
                return ModelResponse(parts=[ToolCallPart("load_skill", {"id": "guide"}, "skill")])
            assert returns[-1].content["id"] == "guide"
            assert returns[-1].content["preloaded"] is True
            assert "instructions" not in returns[-1].content
            assert "PINNED_RULE" in info.instructions
            assert "CHANGED_RULE" not in str((messages, info))
            return ModelResponse(parts=[TextPart("done")])

        features = RuntimeFeatures("canonical-skills", workspace_factory=None)
        features.capability(AssetCapability(assets), scope="runtime")
        features.agent("default", allow_tools=(), allow_skills=("guide",), preload_skills=("guide",), allow_subagents=())
        model_features(_Models(_UsageFunctionModel(model)), features)
        async with _open_runtime(tmp_path, features) as (state, runtime):
            actor = runtime.default_principal
            await runtime.sessions.create_turn_session("session", principal=actor, idempotency_key="create")
            turn = await runtime.sessions.start_turn("session", "Load the guide", agent="default", principal=actor, idempotency_key="first")
            result = await turn.wait_final(timeout_seconds=10)
            assert result.status is ExecutionStatus.SUCCEEDED
            assert result.view["output"] == {"text": "done"}
            row = await state.session_turn_reader.get_turn(turn.key)
            pinned, = row["request_json"]["preload_skills"]
            assert SkillInput.from_payload(pinned).source.declaration.asset == original
            assert "PINNED_RULE" not in str(row["request_json"])
    finally:
        await assets.close()


@pytest.mark.asyncio
async def test_native_session_executes_selected_mcp_tool_once(tmp_path, monkeypatch):
    from .test_mcp_remote import _RemoteModels, _group, _serve, _spec

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    async with _serve() as remote:
        features = model_features(_RemoteModels(), _group(_spec(remote), workspace_factory=None))
        async with _open_runtime(tmp_path, features) as (_state, runtime):
            actor = runtime.default_principal
            await runtime.sessions.create_turn_session("session", principal=actor, idempotency_key="create")
            first = await runtime.sessions.start_turn("session", "Echo", agent="default", principal=actor, idempotency_key="first")
            result = await first.wait_final(timeout_seconds=10)
            assert result.status is ExecutionStatus.SUCCEEDED
            replay = await runtime.sessions.start_turn("session", "Echo", agent="default", principal=actor, idempotency_key="first")
            assert replay.key == first.key
            assert (await replay.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
            assert len(remote.effects) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("checkpoints", "field", "invalid", "hint"), [
    (False, "offset", -1, "non-negative"),
    (False, "limit", 201, "1 to 200"),
    (True, "offset", -1, "non-negative"),
    (True, "limit", 0, "positive"),
])
async def test_native_session_read_range_routes_correction_to_its_field(
    tmp_path, checkpoints: bool, field: str, invalid: int, hint: str,
) -> None:
    from linktools.ai.workspace import Workspace
    from ._runtime_test_helpers import is_tool_retry, workspace_features

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "note.txt").write_text("the requested line\n", encoding="utf-8")
    requests = 0

    async def model(messages, info):
        nonlocal requests
        requests += 1
        if requests == 1:
            tool, = info.function_tools
            schema = tool.parameters_json_schema
            assert tool.name == "read_file"
            assert schema["required"] == ["path"]
            if checkpoints:
                assert set(schema["properties"]) == {"path", "as_file", "offset", "limit", "cursor", "full_metadata"}
            else:
                assert set(schema["properties"]) == {"path", "offset", "limit"}
                assert schema["properties"]["offset"]["default"] == 0
                assert schema["properties"]["limit"]["default"] == 100
            return ModelResponse(parts=[ToolCallPart("read_file", {"path": "note.txt", field: invalid}, "bad")])
        receipt = messages[-1].parts[-1]
        if requests == 2:
            assert is_tool_retry(receipt)
            assert isinstance(receipt.content, str)
            assert receipt.content.startswith(f"{field}:")
            assert hint in receipt.content
            return ModelResponse(parts=[ToolCallPart("read_file", {"path": "note.txt"}, "fixed")])
        assert isinstance(receipt, ToolReturnPart)
        assert "the requested line" in str(receipt.content)
        return ModelResponse(parts=[TextPart("done")])

    features = workspace_features("read-preview-contract", workspace=Workspace.load(root))
    features.agent("default", allow_tools=("read_file",), allow_skills=(), allow_subagents=())
    model_features(_Models(_UsageFunctionModel(model)), features)
    async with _open_runtime(tmp_path / "state", features, checkpoints=checkpoints) as (_state, runtime):
        actor = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=actor, idempotency_key="create")
        turn = await runtime.sessions.start_turn(
            "session", "Read the note", agent="default", principal=actor, idempotency_key="first",
        )
        result = await turn.wait_final(timeout_seconds=10)
        assert result.status is ExecutionStatus.SUCCEEDED, result
        assert requests == 3


@pytest.mark.asyncio
async def test_checkpointless_session_reads_file_and_truncates_parallel_listing(tmp_path) -> None:
    from linktools.ai.workspace import Workspace
    from ._runtime_test_helpers import workspace_features

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "00-note.txt").write_text("the requested line\n", encoding="utf-8")
    for index in range(80):
        (root / f"item-{index:03d}-{'x' * 70}.txt").touch()

    async def model(messages, info):
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            tools = {tool.name: tool.parameters_json_schema for tool in info.function_tools}
            assert set(tools["read_file"]["properties"]) == {"path", "offset", "limit"}
            return ModelResponse(parts=[
                ToolCallPart("read_file", {"path": "00-note.txt"}, "read"),
                ToolCallPart("list_files", {"path": "."}, "list"),
            ])
        receipts = {
            part.tool_call_id: part for part in messages[-1].parts if isinstance(part, ToolReturnPart)
        }
        assert set(receipts) == {"read", "list"}
        assert all(receipt.outcome == "success" for receipt in receipts.values())
        assert "the requested line" in str(receipts["read"].content)
        listing = receipts["list"].content
        assert "00-note.txt" in listing
        assert listing.endswith("[truncated: narrow path or include_glob]")
        assert len(json.dumps(listing, ensure_ascii=False).encode("utf-8")) <= 4096
        return ModelResponse(parts=[TextPart("done")])

    features = workspace_features("parallel-file-preview", workspace=Workspace.load(root))
    features.agent("default", allow_tools=("read_file", "list_files"), allow_skills=(), allow_subagents=())
    model_features(_Models(_UsageFunctionModel(model)), features)
    async with _open_runtime(tmp_path / "state", features, checkpoints=False) as (_state, runtime):
        actor = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=actor, idempotency_key="create")
        turn = await runtime.sessions.start_turn(
            "session", "Read the note and list the directory", agent="default",
            principal=actor, idempotency_key="first",
        )
        result = await turn.wait_final(timeout_seconds=10)
        assert result.status is ExecutionStatus.SUCCEEDED, result
