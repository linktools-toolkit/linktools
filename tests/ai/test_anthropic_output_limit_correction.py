#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Anthropic output-limit correction uses the already settled tool receipt."""
import json

import httpx2
import pytest
from pydantic_ai.capabilities import AbstractCapability

from linktools.ai.capability import AgentContext
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.model import _anthropic, create_model_binding
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from .test_official_runtime_recovery import _RecoverySessionPolicy
from .test_output_limit_correction import Answer, _http_runtime
from .test_output_only_tool_policy import _sse


def _response(*, block, delta, stop, sequence, output_tokens=3):
    usage = {"input_tokens": 10, "output_tokens": output_tokens}
    message = {
        "id": f"message-{sequence}", "type": "message", "role": "assistant",
        "model": "fixture", "content": [], "stop_reason": None,
        "stop_sequence": None, "usage": {**usage, "output_tokens": 0},
    }
    return _sse([
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": block},
        {"type": "content_block_delta", "index": 0, "delta": delta},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
         "usage": {"output_tokens": output_tokens}},
        {"type": "message_stop"},
    ])


_CUTOFF_PROMPT = "State each finding once and stop after the required final result."
_CUSTOM_PROMPT = "Include a concise summary of the confirmed findings."


@pytest.mark.asyncio
@pytest.mark.parametrize(("cutoffs", "model_output_retries", "output_retries", "calls", "succeeds", "custom_prompt"), [
    pytest.param(1, None, 0, 3, True, False, id="default-independent-of-validation"),
    pytest.param(2, None, None, 3, False, False, id="default-budget-exhausted"),
    pytest.param(1, 0, None, 2, False, True, id="disabled"),
    pytest.param(2, 2, None, 4, True, True, id="two-corrections-succeed"),
    pytest.param(3, 2, None, 4, False, False, id="two-corrections-exhausted"),
])
async def test_anthropic_max_tokens_uses_receipt_without_replaying_tool(
    monkeypatch, tmp_path, cutoffs, model_output_retries, output_retries, calls, succeeds, custom_prompt,
):
    requests = []
    effects = []

    async def work(_ctx: AgentContext[None]) -> str:
        effects.append("work")
        return "saved receipt"

    def handler(request):
        body = json.loads(request.content)
        assert body.get("stream")
        requests.append(body)
        step = len(requests)
        if 2 <= step <= cutoffs + 1:
            return _response(block={"type": "text", "text": ""},
                             delta={"type": "text_delta", "text": '{"value":'},
                             stop="max_tokens", sequence=step, output_tokens=32768)
        assert step in (1, cutoffs + 2)
        name = "work" if step == 1 else "final_result"
        return _response(
            block={"type": "tool_use", "name": name, "id": f"tool-{step}", "input": {}},
            delta={"type": "input_json_delta", "partial_json": "{}" if step == 1 else '{"value":7}'},
            stop="tool_use", sequence=step,
        )

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **kwargs))
    binding = create_model_binding(
        api="anthropic", model="fixture", base_url="https://offline.invalid/v1",
        api_key="synthetic", max_retries=0, model_settings={"max_tokens": 32768},
    )
    policy = _RecoverySessionPolicy()
    prompts = {"output_token_limit_exceeded": _CUTOFF_PROMPT} if custom_prompt else None
    async with _http_runtime(tmp_path / "run.sqlite", binding, work, policy,
                             custom_finalization=False, model_output_retries=model_output_retries,
                             output_retries=output_retries, retry_prompts=prompts) as (runtime, state):
        principal = runtime.default_principal
        async with TaskEngine.open(persistence=state, context=runtime.context, authorization=policy) as engine:
            task = Task.from_agent("probe.agent", runtime.agents.get())
            run = await engine.with_definitions(task).start(TaskGraph("graph-cutoff", (
                TaskNode("audit", task=task, input=AgentTaskInput("use work and answer"), output_type=Answer),
            )), idempotency_key="one", principal=principal)
            await run.wait(timeout_seconds=15)
            assert effects == ["work"]
            assert requests[1]["max_tokens"] == 32768
            execution_id = (await run.execution("audit")).execution_id
            receipts = await state.checkpoint.tools.list_by_execution(execution_id, tenant_id=principal.tenant_id)
            assert len(receipts) == 1
            assert len(requests) == calls
            assert all(_CUTOFF_PROMPT not in json.dumps(request) for request in requests[:2])
            for correction in requests[2:]:
                prompt = _CUTOFF_PROMPT if custom_prompt else "The response exceeded its output limit."
                assert prompt in json.dumps(correction["messages"])
                assert "do not repeat completed tools" in json.dumps(correction["messages"])
                assert [tool["name"] for tool in correction["tools"]] == ["final_result"]
                results = [block for message in correction["messages"] for block in message["content"]
                           if isinstance(block, dict) and block["type"] == "tool_result"]
                assert len(results) == 1
                assert results[0]["tool_use_id"] == "tool-1"
                assert "saved receipt" in json.dumps(results[0])
            if succeeds:
                output = await run.results(include_content=True)
                assert output.items[0].output == {"value": 7}
            else:
                result = await runtime.executions.result(execution_id, principal=principal)
                assert result.error_code == "MODEL_RESPONSE_INVALID"
                assert result.safe_error_details["reason"] == "output_token_limit_exceeded"
                assert result.safe_error_details.get("stop_reason") == (
                    None if model_output_retries == 0 else "model_output_retry_limit"
                )



class _RejectIncompleteSummary(AbstractCapability):
    async def before_output_process(self, ctx, *, output_context, output):
        if not ctx.partial_output and output == "summary missing":
            raise AIError(ErrorCode.MODEL_RESPONSE_INVALID, safe_details={
                "phase": "model_response", "reason": "application_summary_missing",
            })
        return output


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_reason", [False, True])
async def test_runtime_retries_only_configured_application_reason(monkeypatch, tmp_path, allow_reason):
    sent = []

    async def work(_ctx: AgentContext[None]) -> str:
        pytest.fail("A correction must not run a business tool")

    def handler(request):
        sent.append(json.loads(request.content))
        step = len(sent)
        if step == 2:
            assert not sent[-1].get("tools")
        return _response(
            block={"type": "text", "text": ""},
            delta={"type": "text_delta", "text": "summary missing" if step == 1 else "complete"},
            stop="end_turn", sequence=step,
        )

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **kwargs))
    binding = create_model_binding(
        api="anthropic", model="fixture", base_url="https://offline.invalid/v1",
        api_key="synthetic", max_retries=0, model_settings={"max_tokens": 1024},
    )
    prompts = {"application_summary_missing": _CUSTOM_PROMPT} if allow_reason else {}
    async with _http_runtime(
        tmp_path / "run.sqlite", binding, work, _RecoverySessionPolicy(), custom_finalization=False,
        retry_prompts=prompts, output_capability=_RejectIncompleteSummary(),
    ) as (runtime, _):
        result = (await runtime.agents.get().run("write a summary", timeout_seconds=15)).result
        assert len(sent) == (2 if allow_reason else 1)
        assert _CUSTOM_PROMPT not in json.dumps(sent[0])
        if allow_reason:
            assert _CUSTOM_PROMPT in json.dumps(sent[1]["messages"])
        assert result.status.value == ("SUCCEEDED" if allow_reason else "FAILED")
