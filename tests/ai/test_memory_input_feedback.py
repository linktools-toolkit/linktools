#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model-authored memory text rejections preserve backend failure semantics."""

import asyncio
import traceback
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.memory import InMemoryMemoryStore, MemoryFile

from linktools.ai.capability import (
    MEMORY_STORE, AgentContext, AgentServices, MemoryCapability, PydanticToolControlCapability, ToolCallRetry,
)
from linktools.ai.core import Principal
from linktools.ai.errors import AIError, ErrorCode

from ._runtime_test_helpers import is_tool_retry, tool_run_context


def _memory_context(store: InMemoryMemoryStore, execution_id: str = "run") -> AgentContext[None]:
    return AgentContext(
        app=None, principal=Principal("tester", "tenant", "service"), namespace="memory-tests",
        session_id=None, execution_id=execution_id, session_metadata={}, memory_scope="default",
        services=AgentServices().with_service(MEMORY_STORE, store),
    )


@pytest.mark.asyncio
async def test_memory_tools_isolate_stores_for_each_run() -> None:
    first, second = InMemoryMemoryStore(), InMemoryMemoryStore()
    capability = MemoryCapability().for_tools(("write_memory",))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert {tool.name for tool in info.function_tools} == {"write_memory"}
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        prompt = request.parts[-1]
        if not isinstance(prompt, UserPromptPart):
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart("write_memory", {"content": prompt.content}, tool_call_id="write")])

    agent = Agent(FunctionModel(respond), capabilities=[capability])
    await asyncio.gather(
        agent.run("first", deps=_memory_context(first, "first")),
        agent.run("second", deps=_memory_context(second, "second")),
    )
    for store, content in ((first, "first"), (second, "second")):
        saved = await store.read("memory/MEMORY.md", max_chars=65536)
        assert saved is not None and saved.content.strip() == content


@pytest.mark.asyncio
async def test_selected_memory_tool_without_store_reports_missing_dependency() -> None:
    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("write_memory", {"content": "note"}, tool_call_id="write")])

    agent = Agent(FunctionModel(respond), capabilities=[MemoryCapability().for_tools(("write_memory",))])
    context = replace(_memory_context(InMemoryMemoryStore()), services=AgentServices())

    with pytest.raises(AIError) as raised:
        await agent.run("Save a note", deps=context)

    assert raised.value.code == ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
    assert raised.value.safe_details["phase"] == "memory_toolset"
    assert raised.value.safe_details["reason"] == "memory_store_missing"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "hint"),
    (("private\x00content", "NUL"), ("private\ud800content", "UTF-8")),
)
async def test_memory_input_rejection_precedes_storage(content: str, hint: str) -> None:
    store = InMemoryMemoryStore()
    store.get_operation = AsyncMock(side_effect=AssertionError("storage must not be accessed"))
    store.read = AsyncMock(side_effect=AssertionError("storage must not be accessed"))
    store.write = AsyncMock(side_effect=AssertionError("storage must not be accessed"))
    capability = MemoryCapability().for_tools(("write_memory",))
    toolset = capability.get_toolset()
    assert toolset is not None
    context = replace(tool_run_context(), deps=_memory_context(store))
    tools = await toolset.get_tools(context)
    validator = tools["write_memory"].args_validator_func
    assert validator is not None

    with pytest.raises(ToolCallRetry, match=hint) as raised:
        validator(context, content=content, file="MEMORY.md", old_text=None)

    assert "private" not in str(raised.value)
    diagnostic = "".join(traceback.format_exception(raised.value))
    assert "private" not in diagnostic
    assert "UnicodeEncodeError" not in diagnostic
    store.get_operation.assert_not_called()
    store.read.assert_not_called()
    store.write.assert_not_called()


@pytest.mark.asyncio
async def test_model_can_correct_memory_content_after_feedback() -> None:
    store = InMemoryMemoryStore()
    capability = MemoryCapability().for_tools(("write_memory",))
    requests = 0

    def respond(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        if requests == 1:
            return ModelResponse(parts=[ToolCallPart("write_memory", {"content": "private\x00content"}, tool_call_id="invalid")])
        if requests == 2:
            assert isinstance(messages[-1], ModelRequest)
            feedback = messages[-1].parts[0]
            assert is_tool_retry(feedback)
            assert isinstance(feedback.content, str)
            assert feedback.content.startswith("content:")
            assert "NUL" in feedback.content
            assert "private" not in feedback.content
            return ModelResponse(parts=[ToolCallPart("write_memory", {"content": "valid memory"}, tool_call_id="corrected")])
        return ModelResponse(parts=[TextPart("done")])

    result = await Agent(
        FunctionModel(respond),
        capabilities=[capability, PydanticToolControlCapability()],
        retries=1,
    ).run("Remember this", deps=_memory_context(store))

    assert result.output == "done"
    saved = await store.read("memory/MEMORY.md", max_chars=65536)
    assert saved is not None and saved.content.strip() == "valid memory"
    assert requests == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    (
        ValueError("backend invariant failed"),
        AIError(ErrorCode.STORAGE_UNAVAILABLE),
        AIError(ErrorCode.AUTHORIZATION_DENIED),
    ),
)
async def test_memory_backend_errors_are_not_model_retries(error: Exception) -> None:
    store = InMemoryMemoryStore()
    store.write = AsyncMock(side_effect=error)
    capability = MemoryCapability().for_tools(("write_memory",))
    requests = 0

    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        return ModelResponse(parts=[ToolCallPart("write_memory", {"content": "valid"}, tool_call_id="call")])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[capability, PydanticToolControlCapability()],
    )

    with pytest.raises(type(error)) as raised:
        await agent.run("Remember this", deps=_memory_context(store))

    assert raised.value is error
    assert requests == 1


@pytest.mark.asyncio
async def test_clean_memory_input_does_not_reclassify_corrupt_stored_content() -> None:
    store = InMemoryMemoryStore()
    store.read = AsyncMock(
        return_value=MemoryFile("existing\x00corruption", "1", None, False),
    )
    error = ValueError("stored content is invalid")
    store.write = AsyncMock(side_effect=error)
    capability = MemoryCapability().for_tools(("write_memory",))

    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("write_memory", {"content": "clean new content"}, tool_call_id="call")])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[capability, PydanticToolControlCapability()],
    )

    with pytest.raises(ValueError) as raised:
        await agent.run("Remember this", deps=_memory_context(store))

    assert raised.value is error
    assert "existing\x00corruption" in store.write.await_args.args[1]
