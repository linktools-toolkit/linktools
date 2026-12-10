#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generated delegation names cannot collide with selected native capability tools."""

from pathlib import Path
from typing import Literal
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AgentToolset, FunctionToolset
from linktools.ai.capability import BaseCapability
from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from ._runtime_test_helpers import _Models, _UsageFunctionModel, native_checkpoint

@pytest.mark.asyncio
@pytest.mark.parametrize(("scope", "factory"), [("agent", False), ("agent", True), ("runtime", True)])
@pytest.mark.parametrize("collision", [False, True], ids=("different-name", "same-name"))
async def test_native_capability_cannot_collide_with_delegation(
    tmp_path: Path, collision: bool, factory: bool, scope: Literal["agent", "runtime"],
) -> None:
    name = "delegate_task__summarize"
    host_name = name if collision else "delegate_task__host_note"
    preflight: list[list[tuple[str, list[str]]]] = []
    leaf_runs: list[str] = []
    factory_calls: list[None] = []

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        preflight.append([(t.name, sorted(t.parameters_json_schema.get("properties", {}))) for t in info.function_tools])
        host = next(tool for tool in info.function_tools if tool.name == host_name)
        assert host.toolset_id == "native-host-leaf"
        results = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not results:
            return ModelResponse(parts=[ToolCallPart("list_subagents", {}, tool_call_id="list-fixtures")])
        result = results[-1]
        if result.tool_name == "list_subagents":
            assert result.content == [
                {"id": "plain", "description": "Available subagent plain"},
                {"id": "summarize", "description": "Available subagent summarize", "tool": name},
            ]
            return ModelResponse(parts=[ToolCallPart(
                host_name, {"marker": "fixture"}, tool_call_id="invoke-host",
            )])
        assert (result.tool_name, result.content) == (host_name, "fixture")
        return ModelResponse(parts=[TextPart("done")])

    async def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        leaf_runs.append("child")
        return ModelResponse(parts=[TextPart("child")])

    def host_note(marker: str) -> str:
        leaf_runs.append("host")
        return marker
    namespace = "typed-discovery-conflict"
    features = RuntimeFeatures(namespace)
    features.capability(native_checkpoint(database=tmp_path/"steps.db"), scope="runtime")
    features.model("parent", _Models(_UsageFunctionModel(parent)))
    features.model("child", _Models(_UsageFunctionModel(child)))
    host_toolset = FunctionToolset[AgentContext[None]](id="native-host-leaf")
    host_toolset.add_function(host_note, name=host_name, takes_ctx=False)

    async def create_toolset(_ctx: RunContext[AgentContext[None]]) -> FunctionToolset[AgentContext[None]]:
        factory_calls.append(None)
        return host_toolset

    class NativeHost(BaseCapability[AgentContext[None]]):
        id = "native-host"

        def get_toolset(self) -> AgentToolset[AgentContext[None]]:
            return create_toolset if factory else host_toolset

    features.capability(NativeHost(), scope=scope)
    features.agent("default", model="parent", allow_subagents=("summarize", "plain"),
                   allow_tools=(), allow_skills=(), allow_capabilities=("native-host",) if scope == "agent" else ())
    features.agent("summarize", model="child", allow_tools=(), allow_skills=(),
                   input_schema={"type":"object","properties":{"fixture_id":{"type":"string"}},"required":["fixture_id"]})
    features.agent("plain", model="child", allow_tools=(), allow_skills=())
    async with (Persistence.open(namespace, storage=PersistenceStorage.from_root(tmp_path/"runtime")) as p,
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
            assert not preflight and not leaf_runs
            assert len(factory_calls) == int(factory)
        else:
            assert result.status is ExecutionStatus.SUCCEEDED
            assert sorted(x[0] for x in preflight[0]) == [
                "delegate_task", host_name, name, "list_subagents",
            ]
            assert dict(preflight[0])[name] == ["fixture_id","task"]
            assert leaf_runs == ["host"]
            assert len(factory_calls) == len(preflight) * int(factory)
