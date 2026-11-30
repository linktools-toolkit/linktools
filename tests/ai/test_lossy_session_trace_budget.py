#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Memory admission for optional detached Session Trace evidence."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart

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
