#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Request-specific visibility of the shared tool guide."""

from dataclasses import replace

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import FunctionToolset

from linktools.ai.capability import BaseCapability, ToolPrompt, ToolPromptCapability, ToolUsage


class _DocumentHelp(BaseCapability[bool]):
    def get_tool_usage(self) -> ToolUsage:
        return ToolUsage(title="Documents", tools={"read_document": "Read a document."})


class _FinalAnswerOnly(AbstractCapability[bool]):
    async def before_model_request(
        self, ctx: RunContext[bool], request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        return replace(request_context, model_request_parameters=replace(
            request_context.model_request_parameters, function_tools=[],
        ))


class _Report(BaseModel):
    answer: str


def read_document() -> str:
    return "sample"


@pytest.mark.asyncio
@pytest.mark.parametrize(("allow_read", "final_only", "visible"), [
    (False, False, False),
    (True, False, True),
    (True, True, False),
])
async def test_shared_tool_guide_is_omitted_without_callable_tools(
    allow_read: bool, final_only: bool, visible: bool,
) -> None:
    guide = _DocumentHelp()
    prompt = ToolPrompt()
    prompt.collect(guide, available={"read_document"})
    tools = FunctionToolset[bool](tools=[read_document]).filtered(lambda ctx, tool: ctx.deps)

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert [t.name for t in info.function_tools] == (["read_document"] if visible else [])
        assert "Keep reports concise." in (info.instructions or "")
        assert (info.instructions or "").count("## Tool usage") == int(visible)
        assert ("Read a document." in (info.instructions or "")) is visible
        assert len(info.output_tools) == 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "done"})])

    agent = Agent(FunctionModel(model), deps_type=bool, output_type=_Report,
                  instructions="Keep reports concise.", toolsets=[tools],
                  capabilities=[guide, ToolPromptCapability(prompt), *([_FinalAnswerOnly()] if final_only else [])])
    assert (await agent.run("Finish the report.", deps=allow_read)).output.answer == "done"
