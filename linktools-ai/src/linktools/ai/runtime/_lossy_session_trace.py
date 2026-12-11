#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded, independent Trace delivery for interactive Session attempts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from itertools import chain, islice
from sys import getsizeof
from typing import TYPE_CHECKING

from linktools.core import environ

from ..errors import current_error_log_id, error_log_scope
from ..observe.turn_diagnostics import turn_phase
from ..persistence.contracts import TranscriptSpanRef
from ..persistence.runs import ModelInteractionStateStepArchive, StagedContextSpan, StagingAgentRunStore, StepEvent

if TYPE_CHECKING:
    from ._canonical_trace_interactions import _CapturedTurnInteractions

_logger = environ.get_logger(__name__)
_MAX_BATCH_PAYLOAD_BYTES = 4 * 1024 * 1024
_MAX_BATCHES = 16
_MAX_BATCH_ENTRIES = 256


class BoundedTraceStaging(StagingAgentRunStore):
    """Bound the optional request and tool journal while the turn runs."""

    def __init__(self) -> None:
        super().__init__()
        self.trace_discarded = False
        self._trace_bytes = 0
        self._trace_events_seen = 0

    def _discard_trace(self) -> None:
        self.trace_discarded = True
        self._payloads.clear()
        self._interactions.clear()
        self._interaction_dirty.clear()
        self._prepared_interactions.clear()
        for events in self._events.values():
            events[:] = [event for event in events if not event.event_type.startswith(("MODEL_REQUEST_", "TOOL_CALL_"))]

    def intern_payload(self, agent_run_id: str, payload: bytes) -> tuple[str, int]:
        digest, size = sha256(payload).hexdigest(), len(payload)
        if not self.trace_discarded:
            interned = self._payloads.setdefault(agent_run_id, {})
            if digest not in interned:
                if self._trace_bytes + size > _MAX_BATCH_PAYLOAD_BYTES:
                    self._discard_trace()
                else:
                    interned[digest] = bytes(payload)
                    self._trace_bytes += size
        return digest, size

    def append_event_local(self, event: StepEvent) -> None:
        if event.event_type.startswith(("MODEL_REQUEST_", "TOOL_CALL_")):
            if self.trace_discarded:
                return
            if self._trace_events_seen >= _MAX_BATCH_ENTRIES:
                self._discard_trace()
                return
            self._trace_events_seen += 1
        super().append_event_local(event)

    def stage_model_interaction(self, interaction: object) -> None:
        if not self.trace_discarded:
            super().stage_model_interaction(interaction)

    def prepare_model_interaction(self, interaction: object) -> None:
        if not self.trace_discarded:
            super().prepare_model_interaction(interaction)


@dataclass(frozen=True, slots=True)
class SessionTraceBatch:
    capture: _CapturedTurnInteractions
    outcome: str
    error_code: str | None
    correlation_id: str | None = None


def _trace_bytes_remaining(value: object, remaining: int, depth: int = 0) -> int:
    """Charge retained SDK message content without encoding or copying it."""
    remaining -= getsizeof(value)
    if remaining < 0 or depth == 64:
        return -1
    if isinstance(value, Decimal):
        return remaining if value.is_finite() else -1
    if value is None or isinstance(value, (str, bytes, int, float, date, timedelta)):
        return remaining
    if isinstance(value, (tuple, list)):
        children = iter(value)
    elif isinstance(value, Mapping):
        children = chain.from_iterable(value.items())
    elif is_dataclass(value) and not isinstance(value, type):
        children = (getattr(value, member.name) for member in fields(value))
    else:
        # Unrecognized opaque content cannot be safely charged.
        return -1
    for child in children:
        remaining = _trace_bytes_remaining(child, remaining, depth + 1)
        if remaining < 0:
            break
    return remaining


class LossySessionTrace:
    """Serialize bounded detached batches. A failed write is never retried."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[tuple[ModelInteractionStateStepArchive, SessionTraceBatch, int]] = asyncio.Queue(_MAX_BATCHES)
        self._retained_bytes = 0
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def for_turn(
        self, archive: object, *, turn_id: str, session_id: str,
    ) -> tuple[Callable[[StagingAgentRunStore], None], Callable[[str, str | None], None]]:
        from ._canonical_trace_interactions import _CapturedTurnInteractions

        captured: _CapturedTurnInteractions | None = None

        def capture(staging: StagingAgentRunStore) -> None:
            nonlocal captured
            try:
                with turn_phase("trace_capture", turn_id=turn_id, generation=1):
                    captured = _CapturedTurnInteractions.capture(staging, turn_id, session_id, settled_only=True)
            except Exception as error:
                _logger.warning("Optional Session Trace capture discarded: %s", type(error).__name__)

        def publish(outcome: str, error_code: str | None) -> None:
            nonlocal captured
            pending, captured = captured, None
            if pending is not None:
                try:
                    with turn_phase("trace_admission", turn_id=turn_id, generation=1) as diagnostic:
                        admitted = self.offer(archive, SessionTraceBatch(
                            pending, outcome, error_code, current_error_log_id(),
                        ))
                        if diagnostic is not None:
                            diagnostic.update(admitted=admitted, retained_bytes=self._retained_bytes,
                                              queued_batches=self._queue.qsize())
                except Exception as error:
                    _logger.warning("Optional Session Trace discarded: %s", type(error).__name__)

        return capture, publish

    def offer(self, archive: object, batch: SessionTraceBatch) -> bool:
        if self._closed or self._queue.full() or not isinstance(archive, ModelInteractionStateStepArchive):
            return False
        captured = batch.capture
        entries = len(captured.events) + len(captured.interactions)
        if entries > _MAX_BATCH_ENTRIES:
            return False
        end = 0
        for interaction in captured.interactions:
            for projection in chain(
                (interaction.request_context, interaction.response_context),
                (attempt.response_context for attempt in interaction.stream_attempts or ()),
            ):
                if projection is not None:
                    for part in projection.items:
                        # Trace must never resolve bodies from business archives.
                        if isinstance(part, TranscriptSpanRef):
                            return False
                        if isinstance(part, StagedContextSpan):
                            end = max(end, part.end)
        if end > len(captured.local_messages) or entries + end > _MAX_BATCH_ENTRIES:
            return False
        remaining = _trace_bytes_remaining(
            (captured.run, captured.events, captured.interactions, (), captured.payloads),
            _MAX_BATCH_PAYLOAD_BYTES,
        )
        if remaining < 0:
            return False
        # Spans keep their original indices. Decode only the needed prefix, stopping
        # at the first body that would exceed Trace's detached-batch budget.
        prefix = []
        for message in islice(captured.local_messages, end):
            remaining = _trace_bytes_remaining(message, remaining, depth=2)
            if remaining < 0:
                return False
            prefix.append(message)
        messages = tuple(prefix)
        remaining -= getsizeof(messages) - getsizeof(())
        if remaining < 0:
            return False
        size = _MAX_BATCH_PAYLOAD_BYTES - remaining
        if self._retained_bytes + size > _MAX_BATCHES * _MAX_BATCH_PAYLOAD_BYTES:
            return False
        batch = replace(batch, capture=replace(captured, local_messages=messages))
        self._queue.put_nowait((archive, batch, size))
        self._retained_bytes += size
        if self._task is None:
            self._task = asyncio.create_task(self._write(), name="linktools-session-trace")
        return True

    async def close(self) -> None:
        self._closed = True
        while not self._queue.empty():
            _, _, size = self._queue.get_nowait()
            self._retained_bytes -= size
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _write(self) -> None:
        # A cancelled SQL COMMIT can report an unknown outcome instead of CancelledError.
        while not self._closed:
            archive, batch, size = await self._queue.get()
            try:
                with error_log_scope(batch.correlation_id or "unavailable"):
                    with turn_phase("trace_write", turn_id=batch.capture.run.agent_run_id, generation=1,
                                    batch_bytes=size, queued_batches=self._queue.qsize()):
                        await self._append(archive, batch)
            except Exception as error:
                # Trace may carry model/tool payloads. Never log exception text.
                _logger.warning("Optional Session Trace discarded: %s", type(error).__name__)
            finally:
                self._retained_bytes -= size
                del archive, batch

    @staticmethod
    async def _append(archive: ModelInteractionStateStepArchive, batch: SessionTraceBatch) -> None:
        capture = batch.capture
        event = StepEvent(
            capture.run.agent_run_id,
            {"succeeded": "AGENT_RUN_SUCCEEDED", "waiting": "AGENT_RUN_INTERRUPTED"}.get(
                batch.outcome, "AGENT_RUN_FAILED",
            ),
            0,
            agent_conversation_id=capture.run.agent_conversation_id, agent_id=capture.run.agent_id,
            metadata={"outcome": batch.outcome, **({} if batch.error_code is None else {"error_code": batch.error_code})},
        )
        content_store, append = await capture.prepare_append(archive)
        stores = tuple(dict.fromkeys((archive.state_store, content_store)))

        async def write(transaction):
            run = await archive._append_lossy_session_trace_in_transaction(
                transaction.transaction(archive.state_store), capture.run, (*capture.events, event),
            )
            if run is not None:
                await append(transaction, run)

        await archive.write_lossy_trace(stores, write)
