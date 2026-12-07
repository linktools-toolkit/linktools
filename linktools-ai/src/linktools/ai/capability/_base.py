#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared tool guidance and toolset attachment for native SDK capabilities."""

from collections.abc import Mapping, Set
from copy import copy
from dataclasses import replace
from typing import Self, TypeVar

from pydantic_ai.capabilities import AbstractCapability, AgentInstructions
from pydantic_ai.messages import InstructionPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset

from ..errors import AIError, ErrorCode

from ._tool_prompt import ToolPrompt

_DepsT = TypeVar("_DepsT")
_STANDALONE_TOOL_USAGE = "linktools-tool-usage-standalone"


class BaseCapability(AbstractCapability[_DepsT]):
    """A native capability that works standalone or in Runtime."""

    _run_toolset: AbstractToolset[_DepsT] | None = None
    _unmaterialized_toolset_error: tuple[str, str] | None = None

    def _with_run_toolset(self, toolset: AbstractToolset[_DepsT] | None) -> Self:
        """Attach selected tools without mutating the reusable declaration."""
        capability = copy(self)
        capability._run_toolset = toolset
        capability._unmaterialized_toolset_error = None
        return capability

    def get_toolset(self) -> AbstractToolset[_DepsT] | None:
        if self._unmaterialized_toolset_error is not None:
            phase, reason = self._unmaterialized_toolset_error
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={"phase": phase, "reason": reason})
        return self._run_toolset

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return short notes keyed by the exact registered tool ID."""
        return {}

    def _tool_directory(self) -> tuple[str, str] | None:
        """Return the available directory and its usage note when this capability has one."""
        return None

    def contribute_tool_usage(self, prompt: ToolPrompt, *, available: Set[str] | None = None) -> None:
        """Contribute descriptions without changing any capability state."""
        prompt.add_tool_usage(self.get_tool_usage(), available=available, directory=self._tool_directory())

    def get_instructions(self) -> AgentInstructions[_DepsT]:
        prompt = ToolPrompt()
        self.contribute_tool_usage(prompt)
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
