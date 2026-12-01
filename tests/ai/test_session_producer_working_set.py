#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Terminal ordinary turns release local capture owners, not durable evidence."""

import asyncio
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.capability import AgentContext, SessionCapability, TraceCapability
from linktools.ai.capability.steps import AtomicStepPersistence
from linktools.ai.core import ExecutionStatus, ToolOperationStatus
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.runs import StagingAgentRunStore
from linktools.ai.runtime import Runtime
from linktools.ai.runtime._lossy_session_trace import LossySessionTrace
from linktools.ai.runtime._step_store import RuntimeStepStore
from linktools.ai.runtime._run_hooks import AgentRunCapture
from linktools.ai.runtime._tool import RuntimeToolOperationBridge

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features
from .test_canonical_turn_subagents import _HostAuthorization


@pytest.mark.asyncio
@pytest.mark.parametrize("trace", (False, True))
async def test_joined_session_producer_drops_capture_owners_and_keeps_tool_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trace: bool,
) -> None:
    def read_source(_ctx: AgentContext[None]) -> str:
        """Read fixture source."""
        return "retained tool text"

    released = asyncio.Event()
    steps: list[RuntimeStepStore] = []
    bridges: list[RuntimeToolOperationBridge] = []
    atomic: dict[int, AtomicStepPersistence] = {}
    prepare = AtomicStepPersistence.prepare_model_request
    recorders: dict[int, AgentRunCapture] = {}
    capture_request = AgentRunCapture.before_model_request
    release_step = RuntimeStepStore.release_snapshot_working_set
    release_tools = RuntimeToolOperationBridge.release_turn_working_set
    release_staging = StagingAgentRunStore.release_agent_run_local
    append_trace = LossySessionTrace._append
    trace_published = asyncio.Event()
    released_staging: set[str] = set()

    async def observe_request(capability, ctx, request_context):
        result = await prepare(capability, ctx, request_context)
        assert capability._atomic_model_context is ctx
        atomic[id(capability)] = capability
        return result

    async def observe_capture(capture, ctx, request_context):
        result = await capture_request(capture, ctx, request_context)
        assert capture.live_messages is ctx.messages
        if trace:
            assert capture.recorder.context_projection._source_indices
        recorders[id(capture)] = capture
        return result

    def observe_step(store: RuntimeStepStore) -> None:
        assert store._output_retries_used is not None
        release_step(store)
        steps.append(store)

    def observe_tools(bridge: RuntimeToolOperationBridge) -> None:
        assert not bridge._background_tasks
        assert bridge._operation_observer is not None
        release_tools(bridge)
        bridges.append(bridge)
        released.set()

    def observe_staging(staging: StagingAgentRunStore, run_id: str) -> None:
        assert staging.staged_transcript(run_id).messages
        release_staging(staging, run_id)
        assert staging.staged_transcript(run_id) is None
        released_staging.add(run_id)

    async def write_after_producer_release(archive, batch) -> None:
        await released.wait()
        await append_trace(archive, batch)
        trace_published.set()

    monkeypatch.setattr(LossySessionTrace, "_append", staticmethod(write_after_producer_release))
    monkeypatch.setattr(StagingAgentRunStore, "release_agent_run_local", observe_staging)
    monkeypatch.setattr(AtomicStepPersistence, "prepare_model_request", observe_request)
    monkeypatch.setattr(AgentRunCapture, "before_model_request", observe_capture)
    monkeypatch.setattr(RuntimeStepStore, "release_snapshot_working_set", observe_step)
    monkeypatch.setattr(RuntimeToolOperationBridge, "release_turn_working_set", observe_tools)

    async def model(messages, _info):
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            assert "retained tool text" in str(returns[-1].content)
            assert not released.is_set()
            return ModelResponse(parts=[TextPart("read complete")])
        return ModelResponse(parts=[ToolCallPart("read_source", {}, tool_call_id="read-source")])

    name = "session-producer-working-set"
    features = model_features(_Models(_UsageFunctionModel(model)))
    features.tool(read_source, effect_policy="replay_safe")
    features.capability(SessionCapability(checkpoints=True))
    if trace:
        features.capability(TraceCapability(), scope="runtime")
    features.agent("default", model="default", allow_tools=("read_source",))

    async with (
        Persistence.open(name, storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        turn = await runtime.sessions.start_turn(
            "session", "Read the source", agent="default", principal=principal, idempotency_key="read",
        )
        final = await turn.wait_final(timeout_seconds=5)
        assert final.status is ExecutionStatus.SUCCEEDED
        await asyncio.wait_for(released.wait(), timeout=5)
        [store] = steps
        [bridge] = bridges
        [capture] = atomic.values()
        assert capture._atomic_model_context is None
        assert capture._atomic_live_history is None
        assert capture._atomic_last_snapshot_messages is None
        [recorder] = recorders.values()
        assert recorder.live_messages is None
        assert recorder._captured_request is None and recorder._pending_tool_node is None
        assert recorder.context._last_checkpoint_context is None
        assert not recorder.recorder.transcript_messages()
        assert turn.key.turn_id in released_staging
        assert store._output_retries_used is None
        assert store._commit_boundary is None
        with pytest.raises(RuntimeError, match="canonical step writer has been released"):
            await store.commit_step()
        assert bridge._operation_observer is None
        assert not bridge._decisions and not bridge._effect_receipts and not bridge._tool_events
        [receipt] = await state.checkpoint.tools.list_by_execution(turn.key.turn_id, tenant_id=runtime.tenant_id)
        assert receipt.status is ToolOperationStatus.COMPLETED
        assert receipt.result_payload is not None
        assert final.view["output"] == {"text": "read complete"}
        if trace:
            assert not recorder.recorder.context_projection._source_indices
            await asyncio.wait_for(trace_published.wait(), timeout=5)
            page = await runtime.history.turn_trace("session", turn.key.turn_id, principal=principal)
            assert any(item.payload["kind"] == "MODEL_RESPONSE" for item in page.items)
