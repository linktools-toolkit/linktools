#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from linktools.ai.capability import PydanticToolControlCapability, SubagentCapability, ToolCallRetry
from linktools.ai.core import JsonValue
from linktools.ai.spec import AgentSpec, SubagentRef
pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("allow_files", (False, True))
async def test_declared_child_uses_flat_dedicated_tool_and_corrects_arguments(allow_files: bool) -> None:
    ref = SubagentRef("agent", "summarize_document")
    spec = AgentSpec(ref.id, input_schema={
        "type": "object",
        "properties": {"document_id": {"type": "string", "description": "ID from document list."}},
        "required": ["document_id"],
    })
    calls = []

    async def delegate(ref: SubagentRef, task: str, **arguments: object) -> dict[str, JsonValue]:
        calls.append((ref.id, task, arguments))
        return {"status": "SUCCEEDED", "output": {"summary": "verified"}}

    capability = SubagentCapability(
        (ref,), delegate, input_schemas={ref.id: spec.input_schema}, allow_files=allow_files,
    )
    name = "delegate_task__summarize_document"

    def respond(messages, info):
        assert {tool.name for tool in info.function_tools} == {name, "list_subagents"}
        params = next(tool.parameters_json_schema for tool in info.function_tools if tool.name == name)
        assert set(params["properties"]) == {"task", "document_id"} | ({"files"} if allow_files else set())
        assert params["required"] == ["task", "document_id"]
        for message in reversed(messages):
            for part in message.parts:
                if not isinstance(part, ToolReturnPart):
                    continue
                if part.outcome == "retried":
                    assert part.content == "document_id: Provide the required field from the tool schema."
                    args = {"task": "summarize", "document_id": "document-1"}
                    if allow_files:
                        args["files"] = ["notes.txt"]
                    return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id="valid")])
                assert part.content == {"status": "SUCCEEDED", "output": {"summary": "verified"}}
                return ModelResponse(parts=[TextPart("finished")])
        return ModelResponse(parts=[ToolCallPart(name, {"task": "summarize"}, tool_call_id="invalid")])

    caller = Agent(model=FunctionModel(respond), capabilities=[PydanticToolControlCapability(), capability])
    assert (await caller.run("Test")).output == "finished"
    assert calls == [(ref.id, "summarize", {
        "input": {"document_id": "document-1"},
        "files": ("notes.txt",) if allow_files else (),
        "invocation_id": "valid",
    })]


async def test_generic_route_cannot_call_typed_child_and_reserved_args_do_not_dispatch() -> None:
    refs = (SubagentRef("agent", "structured"), SubagentRef("agent", "legacy"))
    calls = []

    async def delegate(ref: SubagentRef, task: str, *, files: tuple[str, ...], invocation_id: str) -> dict[str, JsonValue]:
        calls.append((ref.id, task))
        return {"output": "legacy result"}

    capability = SubagentCapability(refs, delegate, input_schemas={"structured": {
        "type": "object", "properties": {}, "additionalProperties": False,
    }})
    assert capability.delegation_tool_names == ("delegate_task", "delegate_task__structured")
    with pytest.raises(ToolCallRetry, match="Call `delegate_task__structured` directly"):
        await capability.invoke_named_tool("delegate_task", {"task": "task", "id": "structured"}, invocation_id="call")
    for key in ("files", "id"):
        with pytest.raises(ToolCallRetry, match="Remove fields that are not declared"):
            await capability.invoke_named_tool(
                "delegate_task__structured", {"task": "task", key: "private"}, invocation_id="call",
            )
    assert await capability.invoke_named_tool(
        "delegate_task", {"task": "task", "id": "legacy"}, invocation_id="call",
    ) == {"output": "legacy result"}
    assert calls == [("legacy", "task")]


@pytest.mark.parametrize(("invalid", "feedback"), (
    ({"page": "private-invalid-input"}, "Provide a value of type integer."),
    ({}, "Provide the required field from the tool schema."),
))
async def test_nested_subagent_input_retries_at_the_exact_field(
    invalid: dict[str, JsonValue], feedback: str,
) -> None:
    ref = SubagentRef("agent", "structured")
    calls = []

    async def delegate(ref: SubagentRef, task: str, **arguments: object) -> dict[str, JsonValue]:
        calls.append(arguments["input"])
        return {"status": "SUCCEEDED"}

    schema = AgentSpec(ref.id, input_schema={
        "type": "object", "properties": {"documents": {
            "type": "array", "items": {"$ref": "#/$defs/row"},
        }}, "required": ["documents"], "$defs": {"row": {
            "type": "object", "properties": {"page": {"type": "integer"}},
            "required": ["page"], "additionalProperties": False,
        }},
    }).input_schema
    capability = SubagentCapability((ref,), delegate, input_schemas={ref.id: schema})
    name = "delegate_task__structured"

    def respond(messages, info):
        assert any(t.name == name for t in info.function_tools)
        for message in reversed(messages):
            for part in message.parts:
                if not isinstance(part, ToolReturnPart):
                    continue
                if part.outcome == "retried":
                    assert part.content == f"documents[1].page: {feedback}"
                    assert "private-invalid-input" not in str(part.content)
                    assert not calls
                    return ModelResponse(parts=[ToolCallPart(name, {
                        "task": "inspect", "documents": [{"page": 1}, {"page": 2}],
                    }, tool_call_id="fixed")])
                return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart(name, {
            "task": "inspect", "documents": [{"page": 1}, invalid],
        }, tool_call_id="invalid")])

    caller = Agent(model=FunctionModel(respond), capabilities=[PydanticToolControlCapability(), capability])
    assert (await caller.run("Test")).output == "done"
    assert calls == [{"documents": [{"page": 1}, {"page": 2}]}]
