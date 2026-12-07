#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify the durable cut used when reconnecting to a running tool."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing

import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from linktools.ai.capability import AgentContext, TraceCapability
from linktools.ai.core import ExecutionEventType, ExecutionStatus
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, model_features


@pytest.mark.asyncio
async def test_progress_capture_does_not_treat_live_tool_start_as_durable() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    requests = 0

    async def model(
        messages: list[ModelMessage], info: AgentInfo,
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal requests
        requests += 1
        if requests == 1:
            yield {0: DeltaToolCall(name="wait_for_release", json_args="{}", tool_call_id="in-flight")}
        else:
            yield "finished"

    async def wait_for_release(_ctx: AgentContext[None]) -> str:
        entered.set()
        await release.wait()
        return "completed once"

    features = RuntimeFeatures("progress-reconnect")
    features.tool(wait_for_release, effect_policy="none")
    features.agent("default", model="default", allow_tools=("wait_for_release",))
    features.capability(TraceCapability(), scope="runtime")
    model_features(_Models(FunctionModel(stream_function=model)), features)

    async with Persistence.open(
        "progress-reconnect", storage=PersistenceStorage.in_memory(),
    ) as persistence, Runtime.open(persistence=persistence, features=features) as runtime:
        execution = await runtime.agents.get("default").start("Use the waiting tool")
        try:
            async with asyncio.timeout(10):
                await entered.wait()
                # A live notification can precede the stored execution event.
                async with aclosing(execution.watch(include_descendants=False)) as watch:
                    async for event in watch:
                        if event.event.event_type == ExecutionEventType.TOOL_CALL_STARTED:
                            assert event.event.durable_seq is None
                            break
                capture = await execution.capture_progress()
                node, = capture.nodes
                call, = (await execution.history(tool_call_id="in-flight")).items
                assert (call.item_kind, call.tool_call_id, call.status) == ("tool_call", "in-flight", "STARTED")
                assert call.started_at is not None and call.model_request_seq == 1
                assert node.status is ExecutionStatus.STARTED
                assert not any(row.event_type == ExecutionEventType.TOOL_CALL_STARTED
                               for row in (await execution.list_events()).items)
                release.set()
                assert (await execution.wait()).result.status is ExecutionStatus.SUCCEEDED

                rows = (await execution.list_events()).items
                start, = [row for row in rows if row.event_type == ExecutionEventType.TOOL_CALL_STARTED]
                finish, = [row for row in rows if row.event_type == ExecutionEventType.TOOL_CALL_FINISHED]
                assert node.event_seq < start.event_seq < finish.event_seq
                assert isinstance(start.payload, Mapping) and isinstance(finish.payload, Mapping)
                assert start.payload["call_id"] == finish.payload["call_id"] == "in-flight"
                assert start.payload["tool_position"] == finish.payload["tool_position"]

                resumed = [item.event async for item in execution.watch(cursor=capture.cursor)]
                tool_events = [event for event in resumed if event.event_type in {
                    ExecutionEventType.TOOL_CALL_STARTED, ExecutionEventType.TOOL_CALL_FINISHED,
                }]
                observed_start, observed_finish = tool_events
                assert observed_start.durable_seq == start.event_seq
                assert observed_finish.durable_seq == finish.event_seq
        finally:
            release.set()
