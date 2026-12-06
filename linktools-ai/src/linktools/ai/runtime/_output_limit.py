#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bound one native model-step correction to a confirmed output cutoff."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from pydantic_ai import CallToolsNode, ModelRequestNode
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, RawToolArgs, WrapNodeRunHandler
from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, RetryFeedbackPart, RetryInfo, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext, ToolDefinition

from ..capability import AgentContext
from ..errors import AIError, ErrorCode
from ..model.messages import OUTPUT_LIMIT_CORRECTION_METADATA_KEY


def _correction(
    message: ModelMessage | None, execution_id: str,
) -> dict[str, object] | None:
    if isinstance(message, ModelRequest):
        marker = (message.metadata or {}).get(OUTPUT_LIMIT_CORRECTION_METADATA_KEY)
        if isinstance(marker, dict) and marker.get("execution_id") == execution_id:
            return marker
    return None


def _last_request(messages: Sequence[ModelMessage]) -> ModelRequest | None:
    return next((message for message in reversed(messages) if isinstance(message, ModelRequest)), None)


class OutputLimitCorrection(AbstractCapability[AgentContext[object]]):
    """Continue a native, checkpointed run without re-running any tool."""

    def __init__(self, *, enabled: bool) -> None:
        self._enabled = enabled

    async def before_model_request(
        self, ctx: RunContext[AgentContext[object]], request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        marker = _correction(_last_request(ctx.messages), ctx.deps.execution_id)
        if marker is None:
            return request_context
        if marker.get("dispatched") is True:
            raise AIError(ErrorCode.MODEL_RESPONSE_INVALID, safe_details={
                "reason": "corrective_dispatch_outcome_unknown",
            })
        return replace(request_context, model_request_parameters=replace(
            request_context.model_request_parameters, function_tools=[], native_tools=[],
        ))

    async def before_tool_validate(
        self, ctx: RunContext[AgentContext[object]], *,
        call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs,
    ) -> RawToolArgs:
        # On a cold resume the SDK can prepare its tool manager before installing
        # the pending request; deny a hallucinated tool even if it is registered.
        if (tool_def.kind != "output"
                and _correction(_last_request(ctx.messages), ctx.deps.execution_id) is not None):
            raise AIError(ErrorCode.MODEL_RESPONSE_INVALID, safe_details={
                "reason": "output_limit_correction_tool_call",
            })
        return args

    async def wrap_node_run(
        self, ctx: RunContext[AgentContext[object]], *,
        node: AgentNode[AgentContext[object]], handler: WrapNodeRunHandler[AgentContext[object]],
    ) -> NodeResult[AgentContext[object]]:
        correcting = isinstance(node, CallToolsNode) and _correction(
            _last_request(ctx.messages), ctx.deps.execution_id,
        ) is not None
        result = await handler(node)
        if correcting and isinstance(result, ModelRequestNode):
            # A malformed correction must not reopen tools through another retry.
            raise AIError(ErrorCode.MODEL_RESPONSE_INVALID, safe_details={
                "reason": "output_limit_correction_failed",
            })
        return result

    async def on_node_run_error(
        self, ctx: RunContext[AgentContext[object]], *,
        node: AgentNode[AgentContext[object]], error: Exception,
    ) -> NodeResult[AgentContext[object]]:
        if not self._enabled or not isinstance(error, OutputTokenLimitExceeded) or not isinstance(node, CallToolsNode):
            raise error
        response = node.model_response
        if (response.finish_reason != "length" or response.state != "complete"
                or any(not isinstance(part, (TextPart, ThinkingPart)) for part in response.parts)
                or any(_correction(message, ctx.deps.execution_id) is not None for message in ctx.messages)):
            raise error
        return ModelRequestNode(ModelRequest(
            parts=[RetryFeedbackPart(
                content="The response exceeded its output limit. Return a complete concise answer "
                        "using the results already collected; do not repeat completed tools.",
                retry=RetryInfo(cause="validation_error"),
            )],
            metadata={OUTPUT_LIMIT_CORRECTION_METADATA_KEY: {
                "execution_id": ctx.deps.execution_id, "dispatched": False,
            }},
        ))
