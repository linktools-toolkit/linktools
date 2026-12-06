#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A successful registered tool can confirm delivery of only some requested items."""

from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.tools import ToolReturn
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.capability import AgentContext, TraceCapability
from linktools.ai.migrate import provision_database
from linktools.ai.model.messages import TOOL_DELIVERY_METADATA_KEY
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features


@pytest.mark.asyncio
@pytest.mark.parametrize("delivered,summary", [(1, "1/2"), (2, None), (0, None)])
async def test_registered_tool_delivery_is_same_in_live_and_cold_trace(
    tmp_path: Path, delivered: int, summary: str | None,
) -> None:
    async def read_batch(_context: AgentContext[None]) -> ToolReturn:
        return ToolReturn({"items_delivered": delivered}, metadata={
            TOOL_DELIVERY_METADATA_KEY: {"delivered": delivered, "requested": 2},
            "private_fixture": "not-for-trace",
        })

    async def model(messages, _info):
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse([TextPart("done")])
        return ModelResponse([ToolCallPart("read_batch", {}, "batch-1")])

    @asynccontextmanager
    async def open_runtime(*, init: bool = False):
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'state.db'}")
        try:
            if init:
                await provision_database(engine)
            features = RuntimeFeatures("tool-batch", defaults={"execution": {"retain_history": True}})
            features.tool(read_batch)
            features.agent("default", model="default", allow_tools=("read_batch",))
            features.capability(TraceCapability())
            async with Persistence.open("tool-batch", storage=PersistenceStorage.sql(engine)) as state:
                async with Runtime.open(persistence=state, features=model_features(
                    _Models(_UsageFunctionModel(model)), features,
                )) as runtime:
                    yield runtime
        finally:
            await engine.dispose()

    seen = []

    async def capture(observation):
        event = observation.event
        if event.event_type == "TOOL_CALL_FINISHED" and event.payload.get("call_id") == "batch-1":
            seen.append(event.payload)

    async with open_runtime(init=True) as runtime:
        execution = await runtime.agents.get().start("Read both items")
        await execution.wait(timeout_seconds=10, on_event=capture, include_event_content=False)
        execution_id = execution.execution_id

    async with open_runtime() as fresh:
        trace = await fresh.executions.trace(execution_id, principal=fresh.default_principal)
        stored, = [item.payload for item in trace.items if item.payload["kind"] == "TOOL_RESULT"]
        for include_content in (False, True):
            history = await fresh.executions.history(
                execution_id, principal=fresh.default_principal, include_content=include_content,
            )
            receipt, = [item for item in history.items if item.item_kind == "tool_result"]
            assert receipt.tool_delivery == summary
            if not include_content:
                assert receipt.content is None

    live, = seen
    for payload in (live, stored):
        assert payload["status"] == "SUCCEEDED"
        assert payload.get("tool_delivery") == summary
        assert "not-for-trace" not in repr(payload)


def test_session_process_uses_same_delivery_annotation_without_changing_status() -> None:
    from pydantic_ai.messages import ModelRequest
    from linktools.ai.history._session_timeline import _project_turn_tool_process
    from linktools.ai.session import project_tool_process_event

    returned = ToolReturnPart("read_batch", "done", tool_call_id="batch-1", metadata={
        TOOL_DELIVERY_METADATA_KEY: {"delivered": 1, "requested": 2},
    })
    (recorded,) = _project_turn_tool_process((
        ModelResponse([ToolCallPart("read_batch", {}, "batch-1")]), ModelRequest([returned]),
    ))
    live = project_tool_process_event("TOOL_CALL_FINISHED", {
        "call_id": "batch-1", "tool_name": "read_batch", "status": "SUCCEEDED", "tool_delivery": "1/2",
    })
    assert live is not None
    assert (recorded.status, recorded.tool_delivery) == (live.status, live.tool_delivery) == ("SUCCEEDED", "1/2")


def test_unknown_tool_effect_retains_authoritative_status() -> None:
    from datetime import datetime, timezone
    from linktools.ai.history._projection import _trace_payload
    from linktools.ai.persistence.runs import StepEvent, TOOL_ERROR_CODE_METADATA_KEY

    projected = _trace_payload(StepEvent(
        "run-1", "TOOL_CALL_FAILED", 2, tool_call_id="batch-1", tool_name="read_batch",
        timestamp=datetime.now(timezone.utc), metadata={
            TOOL_ERROR_CODE_METADATA_KEY: "TOOL_EFFECT_UNKNOWN", TOOL_DELIVERY_METADATA_KEY: "1/2",
        },
    ), agent_run_seq=1, depth=0)
    assert projected is not None
    assert projected["status"] == "EFFECT_UNKNOWN"
    assert "tool_delivery" not in projected
