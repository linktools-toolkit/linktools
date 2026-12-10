#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cold output-limit correction keeps only the active model request's media."""

from dataclasses import replace

import pytest
from pydantic_ai import CallToolsNode, ModelRequestNode, UserPromptNode
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart

from linktools.ai.model.messages import OUTPUT_LIMIT_CORRECTION_METADATA_KEY
from linktools.ai.runtime import _output_limit


def test_recovered_correction_chain_keeps_only_same_execution_and_confirmed_length() -> None:
    def request(execution_id, dispatched, reason=_output_limit.MODEL_OUTPUT_LIMIT_REASON):
        return ModelRequest(parts=[], metadata={OUTPUT_LIMIT_CORRECTION_METADATA_KEY: {
            "execution_id": execution_id, "dispatched": dispatched, "reason": reason,
        }})

    old = ModelRequest(parts=[UserPromptPart("older")])
    current = ModelRequest(parts=[UserPromptPart("current")])
    cutoff = ModelResponse(parts=[], finish_reason="length")
    first = request("current", True)
    second = request("current", False)
    history = [old, ModelResponse(parts=[TextPart("seen")], finish_reason="stop"), current, cutoff,
               first, cutoff, second]
    start = _output_limit.unconsumed_correction_start

    assert start(history, "current") == 2
    assert start(history, "other") is None
    assert start([*history[:-1], request("current", True)], "current") is None
    assert start([*history[:-2], replace(cutoff, finish_reason="stop"), second], "current") is None
    assert start([*history[:-2], replace(cutoff, state="incomplete"), second], "current") is None
    assert start([*history[:-1], request("current", False, reason="different")], "current") is None
    assert start([*history[:-3], request("other", True), cutoff, second], "current") == 4
    assert start([*history, ModelResponse(parts=[TextPart("done")], finish_reason="stop")], "current") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("resume", "reason", "parts", "prepares_tools"), (
    (True, "length", [], True),
    (True, "length", [TextPart("partial")], True),
    (False, "length", [], False),
    (True, "stop", [], False),
    (True, "length", [ToolCallPart("effect", "{}", "tool-1")], False),
))
async def test_only_recovered_confirmed_cutoff_is_requeued_without_a_model_request(
    resume, reason, parts, prepares_tools,
) -> None:
    from types import SimpleNamespace

    response = ModelResponse(parts=parts, finish_reason=reason)
    context = SimpleNamespace(messages=[response])
    original = ModelRequestNode(ModelRequest(parts=[]))

    async def prepare(node):
        return original

    correction = _output_limit.OutputLimitCorrection(
        _output_limit.ModelOutputRetryPolicy(), resume_pending_response=resume,
    )
    result = await correction.wrap_node_run(context, node=UserPromptNode(None), handler=prepare)
    if prepares_tools:
        assert isinstance(result, CallToolsNode)
        assert result.model_response is response
    else:
        assert result is original
