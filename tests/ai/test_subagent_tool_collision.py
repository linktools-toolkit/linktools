#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generated delegation names cannot collide with selected host tools."""

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo

from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, _UsageFunctionModel, native_checkpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("collision", [False, True])
async def test_mixed_discovery_and_host_collision(tmp_path: Path, collision: bool) -> None:
    name = "delegate_task__summarize"
    host_name = name if collision else "delegate_task__host_note"
    preflight: list[list[tuple[str, list[str]]]] = []
    leaf_runs: list[str] = []

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        preflight.append([(t.name, sorted(t.parameters_json_schema.get("properties", {}))) for t in info.function_tools])
        results = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not results:
            return ModelResponse(parts=[ToolCallPart("list_subagents", {}, tool_call_id="list-fixtures")])
        result = results[-1]
        assert result.content == [
            {"id": "plain", "description": "Available subagent plain"},
            {"id": "summarize", "description": "Available subagent summarize", "tool": name},
        ]
        return ModelResponse(parts=[TextPart("done")])

    async def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        leaf_runs.append("child")
        return ModelResponse(parts=[TextPart("child")])

    def host_note(_ctx: AgentContext[None], marker: str) -> str:
        leaf_runs.append("host")
        return marker

    namespace = "typed-discovery-conflict"
    features = RuntimeFeatures(namespace)
    features.capability(native_checkpoint(database=tmp_path / "steps.db"), scope="runtime")
    features.model("parent", _Models(_UsageFunctionModel(parent)))
    features.model("child", _Models(_UsageFunctionModel(child)))
    features.tool(host_note, name=host_name, effect_policy="none")
    features.agent("default", model="parent", allow_subagents=("summarize", "plain"),
                   allow_tools=(host_name,), allow_skills=())
    features.agent("summarize", model="child", allow_tools=(), allow_skills=(),
                   input_schema={"type":"object","properties":{"fixture_id":{"type":"string"}},"required":["fixture_id"]})
    features.agent("plain", model="child", allow_tools=(), allow_skills=())
    async with (Persistence.open(namespace, storage=PersistenceStorage.from_root(tmp_path / "runtime")) as p,
                Runtime.open(persistence=p, features=features) as runtime):
        try:
            execution = await runtime.agents.get().start("Discover local fixture agents.")
            result = (await execution.wait(timeout_seconds=5)).result
        except AIError as e:
            assert collision and e.code is ErrorCode.CAPABILITY_CONFLICT
            assert e.safe_details["tool_name"] == name
            assert not preflight and not leaf_runs
            return
        if collision:
            assert result.status is ExecutionStatus.FAILED
            assert result.error_code == ErrorCode.CAPABILITY_CONFLICT.value
            assert result.safe_error_details["tool_name"] == name
            assert not preflight and not leaf_runs
        else:
            assert result.status is ExecutionStatus.SUCCEEDED
            assert sorted(x[0] for x in preflight[0]) == [
                "delegate_task", host_name, name, "list_subagents",
            ]
            assert dict(preflight[0])[name] == ["fixture_id", "task"]
            assert not leaf_runs
