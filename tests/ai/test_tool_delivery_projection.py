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


@pytest.mark.parametrize("delivered", [0, 1, 2])
def test_delegate_summary_keeps_explicit_coverage_and_only_public_status_code(delivered: int) -> None:
    from linktools.ai.model.messages import delegate_result_summary
    from linktools.ai.session import project_tool_process_event

    content = {
        "execution_id": "child-1", "status": "SUCCEEDED",
        "delivery": {"requested": 2, "delivered": delivered, "private": "hidden"},
        "business_status": {"code": "research.reviewed", "reason": "hidden"},
        "output": {"receipt_ref": "hidden"},
    }
    expected = {
        "delivery": {"requested": 2, "delivered": delivered},
        "business_status": {"code": "research.reviewed"},
    }
    receipt = ToolReturnPart("delegate_task", content, tool_call_id="delegate-1")
    assert delegate_result_summary(receipt) == expected
    assert delegate_result_summary(ToolReturnPart("other_tool", content)) is None
    assert delegate_result_summary(ToolReturnPart("delegate_task", {
        "execution_id": "child-1", "status": "SUCCEEDED", "output": content,
    })) is None
    projected = project_tool_process_event("TOOL_CALL_FINISHED", {
        "call_id": "delegate-1", "tool_name": "delegate_task", "status": "SUCCEEDED",
        "delegate_result": content,
    })
    assert projected is not None and projected.delegate_result == expected


@pytest.mark.parametrize(("requested", "delivered", "valid", "partial"), [
    (2, 1, True, True),
    (2, 0, True, False),
    (2, 2, True, False),
    (0, 0, True, False),
    (2, -1, False, False),
    (2, 3, False, False),
    (2, True, False, False),
    (None, 1, False, False),
    (2**53, 1, False, False),
    (2**53 - 1, 1, True, True),
])
def test_partial_delivery_agrees_across_tool_and_delegate_projections(
    requested: int | None, delivered: int, valid: bool, partial: bool,
) -> None:
    from linktools.ai.capability import SubagentCapability
    from linktools.ai.model.messages import PARTIAL_SUCCESS, delegate_result_summary, tool_delivery_summary

    counts = {"requested": requested, "delivered": delivered}
    expected = f"{delivered}/{requested}" if partial else None
    batch = ToolReturnPart("read_batch", "done", metadata={TOOL_DELIVERY_METADATA_KEY: counts})
    assert tool_delivery_summary(batch) == expected

    success = {"execution_id": "child-1", "status": "SUCCEEDED", "delivery": counts}
    projected = SubagentCapability.project_tool_return(success)
    assert isinstance(projected, ToolReturn) == partial
    success_receipt = ToolReturnPart(
        "delegate_task", success, metadata=projected.metadata if isinstance(projected, ToolReturn) else None,
    )
    assert tool_delivery_summary(success_receipt) == expected
    assert delegate_result_summary(success_receipt) == ({"delivery": counts} if valid else None)

    failure = ToolReturnPart(
        "delegate_task", {
            "execution_id": "child-1", "status": "FAILED", "delivery_status": PARTIAL_SUCCESS, "delivery": counts,
        }, outcome="failed",
    )
    assert tool_delivery_summary(failure) is None
    assert delegate_result_summary(failure) == (
        {"delivery_status": PARTIAL_SUCCESS, "delivery": counts} if partial else None
    )


@pytest.mark.asyncio
async def test_registered_delegate_has_same_live_and_recorded_content_free_summary(tmp_path: Path) -> None:
    from linktools.ai.capability import SubagentResult, SubagentResultDetails

    async def project(_result: SubagentResult) -> SubagentResultDetails:
        return {
            "delivery": {"requested": 2, "delivered": 2},
            "business_status": {"code": "research.reviewed", "reason": "not-for-observer"},
        }

    async def parent(messages, _info):
        receipts = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if receipts:
            [receipt] = receipts
            assert receipt.content["business_status"]["reason"] == "not-for-observer"
            return ModelResponse([TextPart("done")])
        return ModelResponse([ToolCallPart("delegate_task", {"id": "child", "task": "Read both items"}, "delegate-1")])

    async def child(_messages, _info):
        return ModelResponse([TextPart("private-child-output")])

    features = RuntimeFeatures("delegate-summary", defaults={"execution": {"retain_history": True}})
    features.model("parent", _Models(_UsageFunctionModel(parent)))
    features.model("child", _Models(_UsageFunctionModel(child)))
    features.agent("default", model="parent", allow_tools=(), allow_subagents=("child",))
    features.agent("child", model="child", allow_tools=(), allow_subagents=())
    features.capability(TraceCapability())
    features.subagent_result_projection = project
    storage = PersistenceStorage.from_root(tmp_path)
    seen = []

    async def capture(observation):
        event = observation.event
        if event.event_type == "TOOL_CALL_FINISHED" and event.payload.get("call_id") == "delegate-1":
            seen.append(event.payload)

    async with (
        Persistence.open("delegate-summary", storage=storage) as state,
        Runtime.open(persistence=state, features=features) as runtime,
    ):
        execution = await runtime.agents.get().start("Get the results")
        await execution.wait(timeout_seconds=10, on_event=capture, include_event_content=False)
        execution_id = execution.execution_id

    async with (
        Persistence.open("delegate-summary", storage=storage) as state,
        Runtime.open(persistence=state, features=features) as fresh,
    ):
        trace = await fresh.executions.trace(execution_id, principal=fresh.default_principal)
        [stored] = [item.payload for item in trace.items if item.payload["kind"] == "TOOL_RESULT"]
        history = await fresh.executions.history(
            execution_id, principal=fresh.default_principal, include_content=False,
        )
        [receipt] = [item for item in history.items if item.item_kind == "tool_result"]

    [live] = seen
    expected = {"delivery": {"requested": 2, "delivered": 2}, "business_status": {"code": "research.reviewed"}}
    assert live["delegate_result"] == stored["delegate_result"] == receipt.delegate_result == expected
    assert live.get("tool_delivery") is None and stored.get("tool_delivery") is None and receipt.tool_delivery is None
    assert receipt.content is None
    assert all(secret not in repr((live, stored, receipt)) for secret in ("not-for-observer", "private-child-output"))
