#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""An output-only correction retains the OpenAI-compatible reasoning/tool exchange."""
import json

import httpx2
import pytest

from linktools.ai.capability import AgentContext
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.model import _openai, create_model_binding
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from .test_model_stream_retry import _event, _Source
from .test_official_runtime_recovery import _RecoverySessionPolicy
from .test_output_limit_correction import Answer, _http_runtime


@pytest.mark.parametrize("partial_text", [False, True], ids=["thinking-only", "thinking-plus-text"])
@pytest.mark.asyncio
async def test_correction_retains_reasoning_and_tool_receipt(monkeypatch, tmp_path, partial_text):
    requests = []
    effects = []
    reasoning = ["Inspect the fixture.", "Use the recorded result.", "Produce the answer."]
    prompt = "State the result once and stop."

    async def work(_ctx: AgentContext[None]) -> str:
        effects.append("work")
        return "synthetic receipt"

    def handler(request):
        body = json.loads(request.content)
        assert body["stream"]
        requests.append(body)
        index = len(requests) - 1
        assert index < 3
        tools = [entry["function"]["name"] for entry in body["tools"]]
        assistant = [m for m in body["messages"] if m["role"] == "assistant"]
        assert [m.get("reasoning_content") for m in assistant] == reasoning[:index]
        if index == 2:
            assert assistant[-1]["content"] == ('{"value":' if partial_text else "")
            assert tools == ["final_result"]
            assert prompt in json.dumps(body["messages"])
            results = [m for m in body["messages"] if m["role"] == "tool"]
            assert [(r["tool_call_id"], r["content"]) for r in results] == [("call-0", "synthetic receipt")]
        else:
            assert "work" in tools
            assert prompt not in json.dumps(body["messages"])
        if index == 1:
            payload, stop = ({"content": '{"value":'} if partial_text else {}), "length"
        else:
            name, arguments = ("work", "{}") if index == 0 else ("final_result", '{"value":7}')
            payload, stop = {"tool_calls": [{"index": 0, "id": f"call-{index}", "type": "function",
                "function": {"name": name, "arguments": arguments}}]}, "tool_calls"
        chunks = [_event({"role": "assistant", "reasoning_content": reasoning[index]}),
                  _event(payload, finish=stop), b"data: [DONE]\n\n"]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=_Source(chunks))

    monkeypatch.setattr(_openai, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **kwargs))
    binding = create_model_binding(
        api="openai", model="deepseek-v4-flash", base_url="https://offline.invalid/v1",
        api_key="synthetic", max_retries=0,
        model_settings={"max_tokens": 32768, "extra_body": {"thinking": {"type": "enabled"}}},
    )
    policy = _RecoverySessionPolicy()
    async with _http_runtime(
        tmp_path / "run.sqlite", binding, work, policy, custom_finalization=False,
        retry_prompts={"output_token_limit_exceeded": prompt},
    ) as (runtime, state):
        principal = runtime.default_principal
        async with TaskEngine.open(persistence=state, context=runtime.context, authorization=policy) as engine:
            task = Task.from_agent("probe.agent", runtime.agents.get())
            run = await engine.with_definitions(task).start(TaskGraph("graph-cutoff", (
                TaskNode("audit", task=task, input=AgentTaskInput("use work and answer"), output_type=Answer),
            )), idempotency_key="one", principal=principal)
            await run.wait(timeout_seconds=15)
            assert len(requests) == 3
            assert effects == ["work"]
            result = await run.results(include_content=True)
            assert result.items[0].output == {"value": 7}
