#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Own the final conversion of LinkTools tool signals to Pydantic controls."""

from collections.abc import Callable
from typing import cast

from linktools.core import environ
from pydantic_ai.capabilities import (
    CapabilityOrdering,
    RawToolArgs,
    ValidatedToolArgs,
    WrapToolValidateHandler,
)
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import RunContext as PydanticRunContext
from pydantic_ai.tools import ToolDefinition

from ..core import JsonValue
from ._base import BaseCapability
from ._context import AgentContext
from ._tool_signal import ToolCallFailed, ToolCallRetry

_OWNS_PYDANTIC_TOOL_CONTROL = True
_logger = environ.get_logger("ai.capability.pydantic_tool_control")


class PydanticToolControlCapability(BaseCapability[AgentContext[object]]):
    """Convert LinkTools tool feedback at the native SDK's outer boundary.

    Add once when composing a standalone Pydantic Agent with LinkTools tools.
    Runtime installs this capability itself and may bind an admission callback
    before the native validation wrappers run. This capability owns no resources.
    Unrelated exceptions and cancellation retain their original semantics.
    """

    def __init__(
        self, *, before_validate: Callable[[ToolCallPart, ToolDefinition], None] | None = None,
        _after_validate: Callable[[ToolCallPart, ToolDefinition, ValidatedToolArgs], None] | None = None,
    ) -> None:
        self.id = "linktools.ai.pydantic-tool-control"
        self._before_validate = before_validate
        self._after_validate = _after_validate

    @classmethod
    def build_model_retry(cls, message: str) -> ModelRetry:
        """Construct SDK retry feedback, including for deferred recovery."""
        return ModelRetry(message)

    @classmethod
    def build_tool_failed(cls, message: str | dict[str, JsonValue]) -> ToolFailed:
        """Construct SDK failed-call feedback, including for deferred recovery."""
        # The SDK copies this value directly into the failed ToolReturnPart,
        # including on deferred replay; its exception annotation is text-only.
        return ToolFailed(cast(str, message))

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="outermost")

    async def wrap_tool_validate(
        self,
        ctx: PydanticRunContext[AgentContext[object]],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> ValidatedToolArgs:
        del ctx
        try:
            if self._before_validate is not None:
                self._before_validate(call, tool_def)
            return await handler(args)
        except ToolCallRetry as error:
            raise self.build_model_retry(error.message) from error
        except ToolCallFailed as error:
            raise self.build_tool_failed(error.content) from error

    async def after_tool_validate(
        self, ctx: PydanticRunContext[AgentContext[object]], *,
        call: ToolCallPart, tool_def: ToolDefinition, args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        if self._after_validate is not None and not ctx.tool_call_approved:
            self._after_validate(call, tool_def, args)
        return args

    async def on_tool_execute_error(
        self,
        ctx: PydanticRunContext[AgentContext[object]],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        error: Exception,
    ) -> None:
        del ctx, args
        if isinstance(error, ToolCallRetry):
            _logger.debug(
                "converting tool call retry: tool=%s call=%s",
                tool_def.name,
                call.tool_call_id,
            )
            raise self.build_model_retry(error.message) from error
        if isinstance(error, ToolCallFailed):
            _logger.debug(
                "converting failed tool call: tool=%s call=%s",
                tool_def.name,
                call.tool_call_id,
            )
            raise self.build_tool_failed(error.content) from error
        raise error


__all__ = ["PydanticToolControlCapability"]
