#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native Session observation and history agree on explicit partial tool delivery."""

from pathlib import Path

import pytest
from pydantic_ai.tools import ToolReturn

from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionEventType, ExecutionStatus
from linktools.ai.execution import ExecutionTreeEvent
from linktools.ai.model.messages import TOOL_DELIVERY_METADATA_KEY

from .test_native_session_sdk_observation import _SessionAuthorization, _model_with_tool, _open_chat
from .test_official_runtime_recovery import _runtime


@pytest.mark.asyncio
async def test_registered_session_tool_delivery_agrees_with_cold_history(tmp_path: Path) -> None:
    calls, effects, observed = [], [], []

    async def checked(_context: AgentContext[None]) -> ToolReturn:
        effects.append("once")
        return ToolReturn({"items": ["confirmed"]}, metadata={
            TOOL_DELIVERY_METADATA_KEY: {"delivered": 1, "requested": 2},
            "internal_fixture": "not-for-observers",
        })

    async def capture(event: ExecutionTreeEvent) -> None:
        if event.event.event_type == ExecutionEventType.TOOL_CALL_FINISHED.value:
            observed.append(event.event.payload)

    database = tmp_path / "session.db"
    model = _model_with_tool(calls)
    async with _runtime(database, model, checked, authorization=_SessionAuthorization()) as (runtime, _, _):
        principal = await _open_chat(runtime)
        completed = await runtime.agents.get().session("chat").run(
            "Read two items", principal=principal, idempotency_key="one", on_event=capture,
        )
        assert completed.result.status is ExecutionStatus.SUCCEEDED
        assert completed.observation_error is None
        turn_id = completed.result.key.turn_id

    async with _runtime(database, model, checked, authorization=_SessionAuthorization()) as (fresh, _, _):
        [recorded] = (await fresh.history.turn_session("chat", principal=principal))["timeline"]["items"]
        assert recorded["turn_id"] == turn_id
        [recorded_tool] = recorded["process"]

    [live_tool] = observed
    assert (
        live_tool["tool_call_id"], live_tool["status"], live_tool["tool_delivery"],
    ) == ("exact-call", "SUCCEEDED", "1/2")
    assert (
        recorded_tool["key"], recorded_tool["status"], recorded_tool["tool_delivery"],
    ) == ("tool:exact-call", "SUCCEEDED", "1/2")
    assert "not-for-observers" not in repr((live_tool, recorded_tool))
    assert len(calls) == 2 and effects == ["once"]
