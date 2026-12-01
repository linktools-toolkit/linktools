#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Memory admission for optional detached Session Trace evidence."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceDomain, PersistenceStorage
from linktools.ai.persistence.runs import (
    AgentRunRecord, ModelInteractionStateStepArchive, StagedContextProjection, StagedContextSpan,
    StagedModelInteraction,
)
from linktools.ai.runtime import _lossy_session_trace as trace_module
from linktools.ai.runtime._canonical_trace_interactions import _CapturedTurnInteractions
from linktools.ai.runtime._lossy_session_trace import LossySessionTrace, SessionTraceBatch


def _batch(turn_id: str, data: bytes, *, include_attachment: bool = True) -> SessionTraceBatch:
    now = datetime.now(timezone.utc)
    messages = (ModelRequest(parts=[UserPromptPart("text")]),
                ModelRequest(parts=[UserPromptPart([BinaryContent(data, media_type="image/png")])]))
    response = StagedContextProjection((StagedContextSpan(0, 2 if include_attachment else 1),))
    interaction = StagedModelInteraction(
        turn_id, 0, 1, "agent", None, {"model": "fixture"}, None, None, response,
        "SUCCEEDED", None, 1, None, now, now,
    )
    capture = _CapturedTurnInteractions(AgentRunRecord(turn_id), (interaction,), (), messages, {})
    return SessionTraceBatch(capture, "succeeded", None)


@pytest.mark.asyncio
async def test_trace_charges_only_retained_message_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    appended = asyncio.Queue()

    async def append(archive: ModelInteractionStateStepArchive, batch: SessionTraceBatch) -> None:
        appended.put_nowait(batch.capture)

    monkeypatch.setattr(LossySessionTrace, "_append", staticmethod(append))
    mailbox = LossySessionTrace()
    async with Persistence.open("trace", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as persistence:
        archive = persistence.run_store.read_store(PersistenceDomain.TRACE)
        assert isinstance(archive, ModelInteractionStateStepArchive)
        try:
            large = b"x" * (6 * 1024 * 1024)
            mailbox.offer(archive, _batch("oversize", large))
            mailbox.offer(archive, _batch("small-prefix", large, include_attachment=False))
            accepted = await asyncio.wait_for(appended.get(), 5)
            assert accepted.run.agent_run_id == "small-prefix"
            assert len(accepted.local_messages) == 1
        finally:
            await mailbox.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("over_budget_prefix", (False, True))
async def test_trace_capture_does_not_decode_unused_staged_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over_budget_prefix: bool,
) -> None:
    from dataclasses import replace

    from linktools.ai.persistence.runs import StagedTranscript, StagingAgentRunStore
    from linktools.ai.persistence import _transcript_staging as transcript_module

    appended = asyncio.Queue()

    async def append(archive: ModelInteractionStateStepArchive, batch: SessionTraceBatch) -> None:
        appended.put_nowait(batch.capture.local_messages)

    monkeypatch.setattr(LossySessionTrace, "_append", staticmethod(append))
    monkeypatch.setattr(trace_module, "_MAX_BATCH_PAYLOAD_BYTES", 16 * 1024)
    mailbox = LossySessionTrace()
    offers = []
    offer = mailbox.offer

    def observe_offer(*args):
        offers.append(offer(*args))

    monkeypatch.setattr(mailbox, "offer", observe_offer)
    batch = _batch("turn", b"x" * (8 * 1024))
    (interaction,) = batch.capture.interactions
    staging = StagingAgentRunStore()
    await staging.register_agent_run(AgentRunRecord("turn", agent_conversation_id="session"))
    tail = ModelRequest(parts=[UserPromptPart([BinaryContent(b"y" * (20 * 1024), media_type="image/png")])])
    messages = (*batch.capture.local_messages, batch.capture.local_messages[-1], tail)
    projection = StagedContextProjection((StagedContextSpan(0, 4 if over_budget_prefix else 1),))
    staging.stage_model_interaction(replace(interaction, response_context=projection))
    staging.stage_transcript("turn", StagedTranscript(messages))
    decode = transcript_module.decode_frozen_model_messages
    decoded_tail = False

    def observe_decode(payload):
        nonlocal decoded_tail
        decoded_tail |= len(payload) > 20 * 1024
        return decode(payload)

    monkeypatch.setattr(transcript_module, "decode_frozen_model_messages", observe_decode)
    async with Persistence.open("trace", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as persistence:
        archive = persistence.run_store.read_store(PersistenceDomain.TRACE)
        try:
            capture, publish = mailbox.for_turn(archive, turn_id="turn", session_id="session")
            capture(staging)
            publish("succeeded", None)
            assert offers == [not over_budget_prefix]
            if not over_budget_prefix:
                assert await asyncio.wait_for(appended.get(), 5) == messages[:1]
            assert not decoded_tail
        finally:
            await mailbox.close()
            await staging.close()


@pytest.mark.asyncio
async def test_trace_byte_limit_includes_stalled_inflight_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace_module, "_MAX_BATCHES", 2)
    monkeypatch.setattr(trace_module, "_MAX_BATCH_PAYLOAD_BYTES", 16 * 1024)
    entered = asyncio.Event()
    release = asyncio.Event()
    appended = asyncio.Queue()

    async def append(archive: ModelInteractionStateStepArchive, batch: SessionTraceBatch) -> None:
        if batch.capture.run.agent_run_id == "stalled":
            entered.set()
            await release.wait()
        appended.put_nowait(batch.capture.run.agent_run_id)

    monkeypatch.setattr(LossySessionTrace, "_append", staticmethod(append))
    mailbox = LossySessionTrace()
    async with Persistence.open("trace", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as persistence:
        archive = persistence.run_store.read_store(PersistenceDomain.TRACE)
        assert isinstance(archive, ModelInteractionStateStepArchive)
        try:
            mailbox.offer(archive, _batch("stalled", b"x" * (12 * 1024)))
            await asyncio.wait_for(entered.wait(), 5)
            mailbox.offer(archive, _batch("queued", b"x" * (12 * 1024)))
            mailbox.offer(archive, _batch("dropped", b"x" * (12 * 1024)))
            release.set()
            assert await asyncio.wait_for(appended.get(), 5) == "stalled"
            assert await asyncio.wait_for(appended.get(), 5) == "queued"
            mailbox.offer(archive, _batch("next", b"x" * (12 * 1024)))
            assert await asyncio.wait_for(appended.get(), 5) == "next"
        finally:
            await mailbox.close()


@pytest.mark.asyncio
async def test_trace_close_exits_when_cancelled_write_reports_unknown_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()

    async def append(archive: ModelInteractionStateStepArchive, batch: SessionTraceBatch) -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as error:
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, "Trace commit is unknown") from error

    monkeypatch.setattr(LossySessionTrace, "_append", staticmethod(append))
    mailbox = LossySessionTrace()
    async with Persistence.open("trace", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as persistence:
        archive = persistence.run_store.read_store(PersistenceDomain.TRACE)
        assert mailbox.offer(archive, _batch("in-flight", b"fixture"))
        await asyncio.wait_for(entered.wait(), 5)
        assert mailbox.offer(archive, _batch("queued", b"fixture"))
        await asyncio.wait_for(mailbox.close(), 5)
        assert not mailbox.offer(archive, _batch("closed", b"fixture"))


@pytest.mark.asyncio
async def test_trace_writer_uses_each_batch_correlation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    from dataclasses import replace

    from linktools.ai.errors import error_log_scope
    from linktools.ai.observe import turn_diagnostics

    async def append(archive: ModelInteractionStateStepArchive, batch: SessionTraceBatch) -> None:
        written.put_nowait(batch.capture.run.agent_run_id)

    written: asyncio.Queue[str] = asyncio.Queue()
    monkeypatch.setattr(LossySessionTrace, "_append", staticmethod(append))
    caplog.set_level("INFO", logger=turn_diagnostics._logger.name)
    mailbox = LossySessionTrace()
    async with Persistence.open("trace", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as persistence:
        archive = persistence.run_store.read_store(PersistenceDomain.TRACE)
        with turn_diagnostics.turn_log_scope(True), error_log_scope("writer-host"):
            try:
                for name in ("first", "second"):
                    assert mailbox.offer(archive, replace(_batch(name, b"fixture"), correlation_id=f"request-{name}"))
                for name in ("first", "second"):
                    assert await asyncio.wait_for(written.get(), 5) == name
            finally:
                await mailbox.close()
    for name in ("first", "second"):
        assert any("phase=trace_write status=completed" in record.getMessage()
                   and f"turn_id={name!r}" in record.getMessage()
                   and f"correlation_id=request-{name}" in record.getMessage()
                   for record in caplog.records)
    assert "correlation_id=writer-host" not in caplog.text


@pytest.mark.asyncio
async def test_discarded_trace_stops_encoding_without_interrupting_tools_or_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

    from linktools.ai.capability import SessionCapability, TraceCapability
    from linktools.ai.core import ExecutionStatus, TenantAuthorizationPolicy
    from linktools.ai.runtime import Runtime
    from linktools.ai.runtime import _trace_capture as capture_module
    from linktools.ai.workspace import Workspace

    from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features, workspace_features

    class WorkspacePolicy(TenantAuthorizationPolicy):
        pass

    monkeypatch.setattr(trace_module, "_MAX_BATCH_PAYLOAD_BYTES", 1)
    hash_count = 0
    projection_count = 0
    hash_payload = trace_module.sha256
    build_projection = capture_module.build_context_projection

    def count_hash(payload):
        nonlocal hash_count
        hash_count += 1
        return hash_payload(payload)

    def count_projection(*args, **kwargs):
        nonlocal projection_count
        projection_count += 1
        return build_projection(*args, **kwargs)

    monkeypatch.setattr(trace_module, "sha256", count_hash)
    monkeypatch.setattr(capture_module, "build_context_projection", count_projection)
    counts_at_dispatch: list[tuple[int, int]] = []

    async def model(messages, _info):
        counts_at_dispatch.append((projection_count, hash_count))
        if len(counts_at_dispatch) == 1:
            return ModelResponse(parts=[ToolCallPart("read_file", {"path": "sample.txt"}, tool_call_id="sample")])
        assert len(counts_at_dispatch) == 2
        result, = (part for part in messages[-1].parts if isinstance(part, ToolReturnPart))
        assert result.outcome == "success" and "sample content" in str(result.content)
        return ModelResponse(parts=[TextPart("durable answer")])

    (tmp_path / "sample.txt").write_text("sample content", encoding="utf-8")
    features = workspace_features("trace-cutoff", workspace=Workspace.load(tmp_path))
    features.capability(SessionCapability(checkpoints=True), scope="runtime")
    features.capability(TraceCapability(), scope="runtime")
    features.agent("default", model="default", allow_tools=("read_file",))
    model_features(_Models(_UsageFunctionModel(model)), features)
    async with (
        Persistence.open("trace-cutoff", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as state,
        Runtime.open(persistence=state, features=features, authorization=WorkspacePolicy()) as runtime,
    ):
        principal = runtime.default_principal
        agent = runtime.agents.get()
        session = await agent.create_session("chat", principal=principal)
        turn = await runtime.sessions.start_turn(
            session.session_id, "Read the file", agent=agent, principal=principal, idempotency_key="turn",
        )
        terminal = await turn.wait_final(timeout_seconds=5)
        assert terminal.status is ExecutionStatus.SUCCEEDED
        assert terminal.view["output"] == {"text": "durable answer"}
        assert await runtime.history.turn_result(session.session_id, turn.key.turn_id, principal=principal) == terminal.view
        assert not (await runtime.history.turn_trace(session.session_id, turn.key.turn_id, principal=principal)).items
        steps = await state.create_step_store()
        try:
            snapshot = await steps.latest_snapshot(run_id=turn.key.turn_id)
            assert snapshot is not None and snapshot.state == "complete"
        finally:
            await steps.close()

    first, second = counts_at_dispatch
    assert first[0] > 0 and first[1] > 0
    assert second == first == (projection_count, hash_count)
