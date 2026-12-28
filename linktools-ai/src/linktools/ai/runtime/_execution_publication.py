#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local execution audit and event publication."""

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING
from linktools.core import environ
from ._execution_buffer import _ExecutionPayloadCapture
from ..core import (
    ExecutionEventType,
    ExecutionStatus,
    JsonValue,
    normalize_json_value,
)
from ..errors import AIError, ErrorCode
from ..persistence.contracts import ExecutionEventAppend
from ..execution import (
    ExecutionRecord,
    ExecutionTerminalCommit,
)

if TYPE_CHECKING:
    from ._execution_buffer import _ExecutionPayloadBuffer
    from ._pending_turn import _PendingExecutionTurns
    from ..execution.events import LiveExecutionEventBroker
    from ..persistence.contracts import EventRepository

_logger = environ.get_logger("ai.runtime.local")


class _RuntimeExecutionPublication:
    """Own buffered execution audit facts, source payload and live event publication."""

    def __init__(
        self, *, pending_turns: "_PendingExecutionTurns", buffer: "_ExecutionPayloadBuffer | None",
        broker: "LiveExecutionEventBroker", events: "EventRepository", tenant_id: str,
    ) -> None:
        self._pending_turns = pending_turns
        self._buffer = buffer
        self._broker = broker
        self._events = events
        self._tenant_id = tenant_id
        self.pending_events: dict[str, list[ExecutionEventAppend]] = {}
        self.pending_locks: dict[str, asyncio.Lock] = {}

    async def append(
        self,
        execution: ExecutionRecord,
        event_type: ExecutionEventType,
        payload: JsonValue,
        *, producer_generation: int | None = None, live_error_message: str | None = None,
    ) -> None:
        normalized = normalize_json_value(payload)
        event_payload = normalized if isinstance(normalized, Mapping) else {"value": normalized}
        async with self.lock(execution.execution_id):
            pending_events = self.pending_events.setdefault(execution.execution_id, [])
            event = ExecutionEventAppend(event_type, event_payload)
            turn = self._pending_turns.get(execution.execution_id, tenant_id=self._tenant_id)
            if self._buffer is not None:
                if producer_generation is not None:
                    self._buffer.require_producer(execution.execution_id, producer_generation)
                previous = None
                if self._buffer.has_scope(execution.execution_id):
                    previous, _ids = await self._buffer.source_prefix(execution.execution_id)
                capture_execution = turn.execution if turn is not None else execution
                reservation = turn.reservation if turn is not None else None
                if previous is not None:
                    capture_execution = replace(
                        capture_execution, stored_user_input=previous.execution.stored_user_input,
                        repository_instructions=(None if previous.execution.input_context is not None
                            or capture_execution.input_context is not None else previous.execution.repository_instructions),
                        input_context=previous.execution.input_context or capture_execution.input_context,
                    )
                    reservation = previous.reservation
                    if previous.terminal is not None:
                        capture_execution = previous.execution
                await self._buffer.append(_ExecutionPayloadCapture(
                    capture_execution, reservation,
                    terminal=None if previous is None else previous.terminal,
                    audit_events=(*(previous.audit_events if previous is not None else ()), event),
                    checkpoint_payload=None if previous is None else previous.checkpoint_payload,
                ))
            pending_events.append(event)
            self._broker.publish_event(
                execution.execution_id,
                event_type,
                event_payload if live_error_message is None else {**event_payload, "content": {"error_message": live_error_message}},
                durable_seq=None,
            )
        _logger.debug(
            "execution audit event buffered: execution=%s type=%s pending=%s",
            execution.execution_id,
            str(event_type),
            len(self.pending_events.get(execution.execution_id, ())),
        )

    async def source_prefix(self, execution_id: str) -> tuple[ExecutionEventAppend, ...]:
        if self._buffer is None or not self._buffer.has_scope(execution_id):
            return tuple(self.pending_events.get(execution_id, ()))
        if self._buffer.settled(execution_id):
            return ()
        captured, _ids = await self._buffer.source_prefix(execution_id)
        start = self._buffer.audit_position(execution_id)
        if captured is None:
            if start:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_audit_prefix", "reason": "captured_audit_prefix_missing"},
                )
            return ()
        if start > len(captured.audit_events):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_audit_prefix", "reason": "audit_start_exceeds_captured_length"},
            )
        return captured.audit_events[start:]

    def confirm_source(self, execution_id: str, count: int) -> None:
        if self._buffer is not None and self._buffer.has_scope(execution_id):
            self._buffer.confirm_audits(
                execution_id, start=self._buffer.audit_position(execution_id), count=count,
            )
        tail = self.pending_events.get(execution_id)
        if tail is not None:
            del tail[:count]
            if not tail:
                self.pending_events.pop(execution_id, None)

    async def prepare_terminal_payload(
        self, current: ExecutionRecord, commit: ExecutionTerminalCommit, *,
        checkpoint_payload: bytes | None = None,
    ) -> tuple[ExecutionTerminalCommit, bytes | None, tuple[str, ...]]:
        buffer = self._buffer
        if buffer is None:
            return commit, checkpoint_payload, ()
        previous = None
        ids: tuple[str, ...] = ()
        if buffer.has_scope(current.execution_id):
            previous, ids = await buffer.source_prefix(current.execution_id)
        if buffer.rejection_settled(current.execution_id):
            if commit.execution.status not in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            return commit, None if previous is None else previous.checkpoint_payload, ids
        logical_execution = commit.execution
        if previous is not None:
            logical_execution = replace(
                logical_execution, stored_user_input=previous.execution.stored_user_input,
                repository_instructions=(None if previous.execution.input_context is not None
                    or logical_execution.input_context is not None else previous.execution.repository_instructions),
                input_context=previous.execution.input_context or logical_execution.input_context,
            )
        logical_commit = replace(commit, execution=logical_execution)
        if (previous is not None and previous.terminal is not None
                and previous.terminal.result.output is not None and commit.result.output is not None
                and previous.terminal.result.output.digest == commit.result.output.digest):
            logical_commit = replace(logical_commit,
                result=replace(logical_commit.result, output=previous.terminal.result.output))
        try:
            await buffer.append(_ExecutionPayloadCapture(
                logical_execution, None if previous is None else previous.reservation,
                terminal=logical_commit, audit_events=() if previous is None else previous.audit_events,
                checkpoint_payload=checkpoint_payload,
            ))
        except AIError as error:
            if (commit.execution.status not in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}
                    or not await buffer.settle_rejection(current.execution_id, error)):
                raise
            # Only definite rejection of this owner's candidate may settle the
            # necessary control outcome from its previously accepted prefix.
            return await self.prepare_terminal_payload(current, commit)
        selected, ids = await buffer.read(current.execution_id)
        if selected.terminal is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "source_terminal_preparation", "reason": "captured_terminal_result_missing"},
            )
        # Source-owned admission fields may already be materialized (promotion).
        # Newly produced result bytes always come from the selected buffer entry.
        selected_commit = replace(selected.terminal, execution=replace(
            selected.execution, stored_user_input=current.stored_user_input,
            repository_instructions=current.repository_instructions, input_context=current.input_context,
        ))
        return selected_commit, selected.checkpoint_payload, ids

    def lock(self, execution_id: str) -> asyncio.Lock:
        return self.pending_locks.setdefault(execution_id, asyncio.Lock())

    def confirm_committed(
        self,
        execution_id: str,
        *,
        pending_count: int,
        durable_seq: int,
    ) -> None:
        if pending_count:
            self._broker.confirm_events(
                execution_id,
                first_event_seq=durable_seq - pending_count,
                count=pending_count,
            )

    def publish_terminal(
        self,
        execution_id: str,
        *,
        event_type: ExecutionEventType,
        payload: JsonValue,
        durable_seq: int,
    ) -> None:
        self._broker.publish_event(
            execution_id,
            event_type,
            payload,
            durable_seq=durable_seq,
        )

    async def publish_persisted_terminal(
        self,
        execution: ExecutionRecord,
    ) -> None:
        if execution.status not in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        } or execution.event_seq < 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_event_publication", "reason": "terminal_status_or_sequence_invalid"},
            )
        page = await self._events.list(
            execution.execution_id,
            tenant_id=self._tenant_id,
            after_event_seq=execution.event_seq - 1,
            limit=1,
        )
        if len(page.items) != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_event_publication", "reason": "expected_exactly_one_terminal_event"},
            )
        event = page.items[0]
        expected_type = (
            ExecutionEventType.EXECUTION_SUCCEEDED
            if execution.status is ExecutionStatus.SUCCEEDED
            else ExecutionEventType.EXECUTION_CANCELLED
            if execution.status is ExecutionStatus.CANCELLED
            else ExecutionEventType.EXECUTION_FAILED
        )
        if (
            event.event_seq != execution.event_seq
            or event.event_type != expected_type
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "terminal_event_publication", "reason": "terminal_event_sequence_or_type_mismatch"},
            )
        self.publish_terminal(
            execution.execution_id,
            event_type=expected_type,
            payload=dict(event.payload),
            durable_seq=event.event_seq,
        )
        self._broker.complete(execution.execution_id)
