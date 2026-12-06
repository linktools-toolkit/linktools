#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use scoped Step metadata to reconnect to active native Agents."""

import asyncio
from collections import Counter
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from sqlalchemy import event as sql_event
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.capability import AgentContext, TraceCapability
from linktools.ai.core import ExecutionEventType, ExecutionStatus, Page
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ExecutionTraceItem, ExecutionTreeEvent
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, _UsageFunctionModel
from .test_execution_root_observation import _handle


@pytest.mark.asyncio
async def test_cold_progress_separates_concurrent_child_tool_calls_and_replays_finishes(tmp_path: Path) -> None:
    models_running, release_models, tools_running, release_tools = (asyncio.Event() for _ in range(4))
    blocked_models = 0
    blocked_tools = 0

    async def blocked_tool(ctx: AgentContext[None], value: str) -> str:
        nonlocal blocked_tools
        blocked_tools += 1
        if blocked_tools == 2:
            tools_running.set()
        await release_tools.wait()
        return value

    async def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal blocked_models
        if any(isinstance(part, ToolReturnPart) for msg in messages for part in msg.parts):
            return ModelResponse(parts=[TextPart("Done")])
        blocked_models += 1
        if blocked_models == 2:
            models_running.set()
        await release_models.wait()
        return ModelResponse(parts=[ToolCallPart(
            "blocked_tool", {"value": "not for progress"}, tool_call_id="blocked-call",
        )])

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for msg in messages for part in msg.parts):
            return ModelResponse(parts=[TextPart("Done")])
        return ModelResponse(parts=[
            ToolCallPart("delegate_task", {"id": "child", "task": "Run one tool"}, tool_call_id=f"delegate-{i}")
            for i in range(2)
        ])

    features = RuntimeFeatures("progress-capture")
    features.model("child", _Models(_UsageFunctionModel(child)))
    features.model("parent", _Models(_UsageFunctionModel(parent)))
    features.agent("default", model="parent", allow_subagents=("child",))
    features.agent("child", model="child", allow_tools=("blocked_tool",))
    features.tool(blocked_tool, effect_policy="replay_safe")
    features.capability(TraceCapability(), scope="runtime")
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'progress.db'}")
    counts: Counter[str] = Counter()
    measuring = False

    def executed(_connection, _cursor, statement, _parameters, _context, _many):
        if measuring:
            counts[statement.split(maxsplit=1)[0].upper()] += 1

    sql_event.listen(engine.sync_engine, "before_cursor_execute", executed)
    try:
        await provision_database(engine)
        async with Persistence.open(
            "progress-capture", storage=PersistenceStorage.sql(engine),
        ) as persistence, Runtime.open(persistence=persistence, features=features) as runtime:
            execution = await runtime.agents.get().start("Delegate in parallel")
            try:
                await asyncio.wait_for(models_running.wait(), 5)
                initial = await execution.capture_progress()
                childs = {node.execution_id for node in initial.nodes if node.agent_id == "child"}
                assert len(childs) == 2
                for model_scope in initial.active:
                    if model_scope.execution_id in childs:
                        model_request, = model_scope.model_requests or ()
                        assert model_request.model_request_seq == 1
                release_models.set()
                await asyncio.wait_for(tools_running.wait(), 5)
                measuring = True
                capture = await execution.capture_progress()
                measuring = False
                scoped = counts.copy()
                assert scoped["SELECT"] and not set(scoped) & {"INSERT", "UPDATE", "DELETE"}
                counts.clear()
                measuring = True
                old = await execution._binding.capture_tree(execution.execution_id, principal=execution.principal)
                for view, _, _ in old:
                    await runtime.executions.model_interactions(view.execution_id, principal=execution.principal,
                        agent_run_seq=view.agent_run_seq, include_content=False, limit=200)
                    await runtime.executions.history(view.execution_id, principal=execution.principal,
                        agent_run_seq=view.agent_run_seq, include_content=False, limit=200)
                measuring = False
                assert scoped["SELECT"] < counts["SELECT"], (scoped, counts)
                assert not set(counts) & {"INSERT", "UPDATE", "DELETE"}

                parent_scope, = (item for item in capture.active if item.execution_id == execution.execution_id)
                assert {item.call_id for item in (parent_scope.tool_calls or ())} == {"delegate-0", "delegate-1"}
                active_keys = set()
                for scope in capture.active:
                    assert scope.model_requests == ()
                    if scope.execution_id in childs:
                        tool, = scope.tool_calls or ()
                        assert (tool.call_id, tool.model_request_seq) == ("blocked-call", 1)
                        active_keys.add((scope.execution_id, scope.agent_run_seq, tool.call_id))
                release_tools.set()
                assert (await execution.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
                finished = []
                async with aclosing(execution.watch_progress(cursor=capture.cursor)) as watch:
                    async for frame in watch:
                        assert isinstance(frame, ExecutionTreeEvent)
                        event = frame.event
                        if event.event_type not in {ExecutionEventType.TOOL_CALL_STARTED, ExecutionEventType.TOOL_CALL_FINISHED}:
                            continue
                        assert "argument_preview" not in event.payload and "delegate_result" not in event.payload
                        if frame.execution_id in childs:
                            key = (frame.execution_id, event.payload["agent_run_seq"], event.payload["call_id"])
                            if event.event_type == ExecutionEventType.TOOL_CALL_STARTED:
                                active_keys.add(key)
                            else:
                                active_keys.remove(key)
                                finished.append(key)
                assert not active_keys and len(finished) == 2
                assert all(item.tool_calls == item.model_requests == () for item in (await execution.capture_progress()).active)
            finally:
                release_tools.set()
                release_models.set()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cold_progress_incomplete_step_page_stays_unknown_and_does_not_read_on_resume() -> None:
    execution, reader, _, _, _ = _handle()
    reader.root = replace(reader.root, agent_run_seq=1)
    reader.child = replace(reader.child, agent_run_seq=1, status=ExecutionStatus.STARTED)
    reads = []

    async def trace(execution_id, *, principal, agent_run_seq, limit):
        assert principal == execution.principal and agent_run_seq == 1 and limit == 200
        reads.append(execution_id)
        if execution_id == "child":
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        return Page((ExecutionTraceItem(execution_id, 1, {"kind": "TOOL_CALL", "agent_run_seq": 1}),), "next")

    reader.trace = trace
    with pytest.raises(AIError) as caught:
        await execution.capture_progress()
    assert caught.value.code is ErrorCode.AUTHORIZATION_DENIED
    assert reads == ["execution", "child"]
    reader.child = replace(reader.child, status=ExecutionStatus.SUCCEEDED)
    capture = await execution.capture_progress()
    assert capture.active[0].model_requests is capture.active[0].tool_calls is None
    assert capture.active[1].model_requests == capture.active[1].tool_calls == ()
    reads.clear()
    async with aclosing(execution.watch_progress(cursor=capture.cursor)) as watch:
        _ = [event async for event in watch]
    assert not reads
