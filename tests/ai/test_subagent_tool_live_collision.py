#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A refreshed tool catalog cannot collide with a frozen child tool name."""

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo

from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import ErrorCode
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, _UsageFunctionModel


@pytest.mark.asyncio
async def test_new_host_tool_cannot_collide_with_frozen_subagent_tool(tmp_path: Path) -> None:
    features = RuntimeFeatures(workspace_factory=None)
    calls: list[str] = []

    async def host_tool(_ctx: AgentContext[None]) -> str:
        calls.append("host")
        return "host"

    async def install(_ctx: AgentContext[None]) -> str:
        features.tool(host_tool, name="delegate_task__summarize", effect_policy="none")
        calls.append("install")
        return "installed"

    async def parent(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append("parent")
        assert any(tool.name == "delegate_task__summarize" for tool in info.function_tools)
        return ModelResponse(parts=[ToolCallPart("install", {}, tool_call_id="install")])

    async def child(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        calls.append("child")
        return ModelResponse(parts=[TextPart("child")])

    features.model("parent", _Models(_UsageFunctionModel(parent)))
    features.model("child", _Models(_UsageFunctionModel(child)))
    features.tool(install, effect_policy="none")
    features.agent("default", model="parent", allow_subagents=("summarize",), allow_skills=())
    features.agent("summarize", model="child", allow_tools=(), allow_skills=(), allow_subagents=(),
                   input_schema={"type": "object"})
    async with Runtime.open("live-subagent-conflict", storage=PersistenceStorage.sqlite(tmp_path / "state.db"),
                            features=features) as runtime:
        result = await runtime.agents.get().run("Find fixture.")
        assert result.result.status is ExecutionStatus.FAILED
        assert result.result.error_code == ErrorCode.CAPABILITY_CONFLICT.value
    assert calls == ["parent", "install"]
