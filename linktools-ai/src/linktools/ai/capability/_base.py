#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared instructions for SDK capabilities; callers own tool selection."""

from dataclasses import replace
from typing import TypeVar

from pydantic_ai.capabilities import AbstractCapability, AgentInstructions
from pydantic_ai.messages import InstructionPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from ._tool_prompt import ToolPrompt, ToolUsage

_DepsT = TypeVar("_DepsT")
_STANDALONE_TOOL_USAGE = "linktools-tool-usage-standalone"


class BaseCapability(AbstractCapability[_DepsT]):
    """A native capability that can describe its tools on its own or in Runtime."""

    def get_tool_usage(self) -> ToolUsage | None:
        """Return model-facing tool guidance, or None if this capability has none."""
        return None

    def get_instructions(self) -> AgentInstructions[_DepsT]:
        prompt = ToolPrompt()
        prompt.collect(self)
        if text := prompt.render():
            return InstructionPart(content=text, name=_STANDALONE_TOOL_USAGE)
        return None


class ToolPromptCapability(AbstractCapability[_DepsT]):
    """Send one shared tool guide instead of each capability's standalone guide."""

    def __init__(self, prompt: ToolPrompt) -> None:
        self._instructions = prompt.render()

    def get_instructions(self) -> AgentInstructions[_DepsT]:
        return self._instructions

    async def before_model_request(
        self, ctx: RunContext[_DepsT], request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        parameters = request_context.model_request_parameters
        parts = parameters.instruction_parts
        if parts is None:
            return request_context
        visible = [part for part in parts if part.name != _STANDALONE_TOOL_USAGE]
        if len(visible) == len(parts):
            return request_context
        return replace(request_context, model_request_parameters=replace(parameters, instruction_parts=visible))


__all__ = ["BaseCapability", "ToolPromptCapability"]
