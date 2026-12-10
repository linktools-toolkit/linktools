#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared instructions for SDK capabilities; callers own tool selection."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TypeVar

from pydantic_ai.capabilities import AbstractCapability, AgentInstructions, CapabilityOrdering
from pydantic_ai.messages import InstructionPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext

from ..core import JsonValue
from ..errors import AIError, ErrorCode
from ._context import AgentContext
from ._services import ServiceKey
from ._tool_prompt import ToolPrompt, ToolUsage

_DepsT = TypeVar("_DepsT")
_AppT = TypeVar("_AppT")
_ServiceT = TypeVar("_ServiceT")
_STANDALONE_TOOL_USAGE = "linktools-tool-usage-standalone"
_SHARED_TOOL_USAGE = "linktools-tool-usage"


class BaseCapability(AbstractCapability[_DepsT]):
    """A native capability that can describe its tools on its own or in Runtime."""

    @classmethod
    def require_service(
        cls,
        ctx: RunContext[AgentContext[_AppT]],
        key: ServiceKey[_ServiceT],
        *,
        code: ErrorCode = ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
        safe_details: Mapping[str, JsonValue] | None = None,
    ) -> _ServiceT:
        """Look up a host-provided service without initializing or owning it."""
        service = ctx.deps.services.get(key)
        if service is None:
            if safe_details is None and code == ErrorCode.RUNTIME_DEPENDENCY_NOT_READY:
                safe_details = {"service": key.name}
            raise AIError(code, safe_details=safe_details)
        return service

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
        text = prompt.render()
        self._instructions = InstructionPart(content=text, name=_SHARED_TOOL_USAGE) if text is not None else None

    def get_instructions(self) -> AgentInstructions[_DepsT]:
        return self._instructions

    def get_ordering(self) -> CapabilityOrdering:
        # A request may remove ordinary tools during preparation (e.g. output correction).
        return CapabilityOrdering(position="innermost")

    async def before_model_request(
        self, ctx: RunContext[_DepsT], request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        parameters = request_context.model_request_parameters
        parts = parameters.instruction_parts
        if parts is None:
            return request_context
        hidden = {_STANDALONE_TOOL_USAGE}
        if not parameters.function_tools:
            hidden.add(_SHARED_TOOL_USAGE)
        visible = [part for part in parts if part.name not in hidden]
        if len(visible) == len(parts):
            return request_context
        return replace(request_context, model_request_parameters=replace(parameters, instruction_parts=visible))


__all__ = ["BaseCapability", "ToolPromptCapability"]
