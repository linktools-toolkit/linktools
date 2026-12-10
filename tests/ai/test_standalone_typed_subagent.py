#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone delegation preserves typed input and committed records through model errors."""

import json
from pathlib import Path

import httpx2
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo

from linktools.ai.agent import AgentRecordRule
from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus, JsonValue
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model import _openai, create_model_binding
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.spec import AgentRecordRef

from ._runtime_test_helpers import _Models, _UsageFunctionModel, native_checkpoint


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ("structured-output-and-data", "failed-with-data", "rate-limit-once", "rate-limit-exhausted", "quota-exhausted"),
)
async def test_standalone_typed_delegation_returns_output_and_recorded_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str,
) -> None:
    tool_name = "delegate_task__summarize"
    task = "Summarize the synthetic fixture."
    record = {"saved": ["fixture-A"]}
    output = {"summary": "Summary of fixture A."}
    saved: list[str] = []
    received: list[ToolReturnPart] = []

    def save_fixture(_ctx: AgentContext[None], fixture_id: str) -> str:
        saved.append(fixture_id)
        return fixture_id

    def record_save(current: JsonValue, result: JsonValue) -> JsonValue:
        assert isinstance(current, list) and isinstance(result, str)
        return [*current, result]

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts
                   if isinstance(part, ToolReturnPart) and part.tool_name == tool_name]
        if returns:
            received.extend(returns)
            return ModelResponse(parts=[TextPart("Delegation finished.")])
        [tool] = [tool for tool in info.function_tools if tool.name.startswith("delegate_task__")]
        assert tool.name == tool_name
        assert "Null (for data or for a field) means unavailable, not empty" in tool.description
        assert set(tool.parameters_json_schema["properties"]) == {"task", "fixture_id"}
        assert set(tool.parameters_json_schema["required"]) == {"task", "fixture_id"}
        return ModelResponse(parts=[ToolCallPart(
            tool_name, {"task": task, "fixture_id": "fixture-A"}, tool_call_id="delegate-fixture",
        )])

    async def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [prompt] = [part for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
        assert tuple(prompt.content) == (task, 'Subagent input (JSON):\n{"fixture_id":"fixture-A"}')
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart(
                "save_fixture", {"fixture_id": "fixture-A"}, tool_call_id="save-fixture",
            )])
        [result] = returns
        assert result.content == "fixture-A"
        if scenario == "failed-with-data":
            raise AIError(ErrorCode.MODEL_UNAVAILABLE, retryable=False)
        [output_tool] = info.output_tools
        return ModelResponse(parts=[ToolCallPart(output_tool.name, output, tool_call_id="final-summary")])

    namespace = "standalone-typed-subagent"
    features = RuntimeFeatures(namespace)
    features.capability(native_checkpoint(database=tmp_path / "steps.db"), scope="runtime")
    features.model("parent", _Models(_UsageFunctionModel(parent)))
    sent: list[dict[str, JsonValue]] = []
    transport_scenario = scenario in {"rate-limit-once", "rate-limit-exhausted", "quota-exhausted"}
    if transport_scenario:
        def handler(request: httpx2.Request) -> httpx2.Response:
            body = json.loads(request.content)
            sent.append(body)
            if len(sent) > 1:
                assert sent[1] == body
                assert any(message["role"] == "tool" and "fixture-A" in message["content"]
                           for message in body["messages"])
                if len(sent) == 2 or scenario == "rate-limit-exhausted":
                    code = "insufficient_quota" if scenario == "quota-exhausted" else "rate_limit_exceeded"
                    return httpx2.Response(429, headers={"Retry-After": "0"}, json={
                        "error": {"code": code, "message": "synthetic 429"},
                    })
                name = next(item["function"]["name"] for item in body["tools"]
                            if item["function"]["name"] != "save_fixture")
                arguments, call_id = output, "final-summary"
            else:
                assert "fixture_id" in request.content.decode()
                name, arguments, call_id = "save_fixture", {"fixture_id": "fixture-A"}, "save-fixture"
            tool_call = {
                "id": call_id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            common = {"id": "chatcmpl-fixture", "created": 1, "model": "fixture-model"}
            assert body["stream"] is True
            parts = [
                {"index": 0, "delta": {"role": "assistant", "tool_calls": [{"index": 0, **tool_call}]},
                 "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": "tool_calls"},
            ]
            return httpx2.Response(200, headers={"Content-Type": "text/event-stream"}, content="".join(
                f"data: {json.dumps({**common, 'object': 'chat.completion.chunk', 'choices': [part]})}\n\n"
                for part in parts
            ) + "data: [DONE]\n\n")

        def client(**kwargs: object) -> httpx2.AsyncClient:
            return httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **kwargs)

        monkeypatch.setattr(_openai, "DefaultAsyncHttpxClient", client)
        features.model("child", create_model_binding(
            api="openai", model="fixture-model", base_url="https://offline.invalid/v1",
            api_key="synthetic", retry_delay=0,
        ))
    else:
        features.model("child", _Models(_UsageFunctionModel(child)))
    features.tool(save_fixture, effect_policy="none")
    features.record(AgentRecordRule(
        id="saved_fixtures", schema={"type": "array", "items": {"type": "string"}}, initial=[],
        on_committed={"save_fixture": record_save},
    ))
    features.agent("default", model="parent", allow_subagents=("summarize",), allow_tools=(), allow_skills=())
    features.agent(
        "summarize", model="child", allow_subagents=(), allow_tools=("save_fixture",), allow_skills=(),
        input_schema={
            "type": "object", "properties": {"fixture_id": {"type": "string"}}, "required": ["fixture_id"],
        },
        output_schema={
            "type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"],
            "additionalProperties": False,
        },
        record={"saved": AgentRecordRef("saved_fixtures")},
    )
    async with (
        Persistence.open(namespace, storage=PersistenceStorage.from_root(tmp_path / "runtime")) as persistence,
        Runtime.open(persistence=persistence, features=features) as runtime,
    ):
        execution = await runtime.agents.get().start("Delegate once.")
        assert (await execution.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
        [child_view] = await runtime.executions.list_children(execution.execution_id, principal=runtime.default_principal)
        assert saved == ["fixture-A"]
        [receipt] = received
        assert receipt.tool_call_id == "delegate-fixture"
        assert receipt.content["execution_id"] == child_view.execution_id
        assert receipt.content["data"] == record
        if transport_scenario:
            assert len(sent) == {"rate-limit-once": 3, "rate-limit-exhausted": 4, "quota-exhausted": 2}[scenario]
        error_code = {
            "failed-with-data": ErrorCode.MODEL_UNAVAILABLE,
            "rate-limit-exhausted": ErrorCode.MODEL_RATE_LIMITED,
            "quota-exhausted": ErrorCode.MODEL_REQUEST_REJECTED,
        }.get(scenario)
        if error_code is not None:
            assert receipt.outcome == "failed"
            assert receipt.content["status"] == "FAILED"
            assert receipt.content["error_code"] == error_code
            assert "output" not in receipt.content
        else:
            assert receipt.outcome == "success"
            assert receipt.content["status"] == "SUCCEEDED"
            assert receipt.content["output"] == output
