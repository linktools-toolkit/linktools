#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bound native model-step corrections to confirmed output cutoffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from pydantic_ai import CallToolsNode, ModelRequestNode
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, RawToolArgs, WrapNodeRunHandler
from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, RetryFeedbackPart, RetryInfo, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import RunContext, ToolDefinition

from ..capability import AgentContext
from ..core import JsonValue
from ..core.defaults import DEFAULTS
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..model.messages import OUTPUT_LIMIT_CORRECTION_METADATA_KEY


MODEL_OUTPUT_LIMIT_REASON = "output_token_limit_exceeded"
MODEL_OUTPUT_RETRY_LIMIT = "model_output_retry_limit"
_DEFAULT_LIMIT_PROMPT = "The response exceeded its output limit. Return a complete concise answer."


def model_output_limit_error(error: Exception, *, retries_exhausted: bool = False) -> AIError:
    details: dict[str, JsonValue] = {"phase": "model_response", "reason": MODEL_OUTPUT_LIMIT_REASON}
    if retries_exhausted:
        details["stop_reason"] = MODEL_OUTPUT_RETRY_LIMIT
    return AIError(
        ErrorCode.MODEL_RESPONSE_INVALID, retryable=False,
        safe_details=details, diagnostics=ErrorDiagnostics.from_exception(error),
    )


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


@dataclass(frozen=True, slots=True)
class ModelOutputRetryPolicy:
    retries: int = DEFAULTS["execution"]["model_output_retries"]
    prompts: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def from_defaults(cls, defaults: Mapping[str, JsonValue]) -> ModelOutputRetryPolicy:
        retries = defaults.get("model_output_retries", DEFAULTS["execution"]["model_output_retries"])
        if type(retries) is not int or retries < 0:
            raise ValueError("execution.model_output_retries must be a non-negative integer")
        prompts = defaults.get("model_output_retry_prompts", {})
        if not isinstance(prompts, dict):
            raise ValueError("execution.model_output_retry_prompts must map reason codes to non-empty prompts")
        configured: dict[str, str] = {}
        for reason, prompt in prompts.items():
            if not reason.strip() or not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("execution.model_output_retry_prompts must map reason codes to non-empty prompts")
            configured[reason] = prompt
        return cls(retries, MappingProxyType(configured))


class OutputLimitCorrection(AbstractCapability[AgentContext[object]]):
    """Continue a native, checkpointed run without re-running any tool."""

    def __init__(self, policy: ModelOutputRetryPolicy) -> None:
        self._policy = policy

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
        if (correcting and isinstance(result, ModelRequestNode)
                and _correction(result.request, ctx.deps.execution_id) is None):
            # A malformed correction must not reopen tools through another retry.
            raise AIError(ErrorCode.MODEL_RESPONSE_INVALID, safe_details={
                "reason": "output_limit_correction_failed",
            })
        return result

    async def on_node_run_error(
        self, ctx: RunContext[AgentContext[object]], *,
        node: AgentNode[AgentContext[object]], error: Exception,
    ) -> NodeResult[AgentContext[object]]:
        if not self._policy.retries or not isinstance(node, CallToolsNode):
            raise error
        response = node.model_response
        if (response.state != "complete" or response.finish_reason == "content_filter"
                or any(not isinstance(part, (TextPart, ThinkingPart)) for part in response.parts)):
            raise error
        if isinstance(error, OutputTokenLimitExceeded) and response.finish_reason == "length":
            reason = MODEL_OUTPUT_LIMIT_REASON
            correction = self._policy.prompts.get(reason, _DEFAULT_LIMIT_PROMPT)
        elif (isinstance(error, AIError) and error.code is ErrorCode.MODEL_RESPONSE_INVALID
              and error.safe_details.get("phase") == "model_response"
              and isinstance(reason := error.safe_details.get("reason"), str)
              and reason in self._policy.prompts):
            correction = self._policy.prompts[reason]
        else:
            raise error
        if sum(_correction(message, ctx.deps.execution_id) is not None
               for message in ctx.messages) >= self._policy.retries:
            if isinstance(error, AIError):
                details = {**error.safe_details, "stop_reason": MODEL_OUTPUT_RETRY_LIMIT}
                raise AIError(
                    error.code, str(error), category=error.category, retryable=error.retryable,
                    operation_id=error.operation_id, safe_details=details, diagnostics=error.diagnostics,
                ) from error
            raise model_output_limit_error(error, retries_exhausted=True) from error
        return ModelRequestNode(ModelRequest(
            parts=[RetryFeedbackPart(
                content=f"{correction}\nUse the results already collected; do not repeat completed tools.",
                retry=RetryInfo(cause="validation_error"),
            )],
            metadata={OUTPUT_LIMIT_CORRECTION_METADATA_KEY: {
                "execution_id": ctx.deps.execution_id, "dispatched": False, "reason": reason,
            }},
        ))
