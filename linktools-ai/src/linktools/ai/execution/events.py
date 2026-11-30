#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable event queries and bounded process-local execution streaming."""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from linktools.core import environ

from ..core import (
    AuthorizationAction,
    AuthorizationPolicy,
    canonical_json_bytes,
    ExecutionDeltaType,
    ExecutionEventType,
    ExecutionStatus,
    JsonValue,
    Page,
    Principal,
    ResourceKind,
    ResourceRef,
    TenantAuthorizationPolicy,
)
from ..errors import AIError, ErrorCode
from ..storage import StreamBatch
from ..execution.stream import (
    OBSERVATION_TIMEOUT, SharedStreamPublisher, SharedStreamEvent, decode_stream_record, deliver_shared_observation,
    local_execution_stream_requested, shared_stream_position, shared_stream_requested, stream_key,
)
from ..observe.stream import is_observation_cleanup, await_stream_cleanup
from . import ExecutionEvent, ExecutionStreamEvent
from ..observe.stream import ExecutionStreamFailure
from . import ExecutionRecord

if TYPE_CHECKING:
    from ..persistence.contracts import EventRepository, ExecutionRepository
    from ..storage import StreamBackend

_logger = environ.get_logger("ai.execution.event")
_DEFAULT_BUFFER_BYTES = 1024 * 1024
_QUEUE_LIMIT = 256
_TERMINAL_EVENT_TYPES = frozenset(
    {
        ExecutionEventType.EXECUTION_SUCCEEDED.value,
        ExecutionEventType.EXECUTION_FAILED.value,
        ExecutionEventType.EXECUTION_CANCELLED.value,
    }
)
_OBSERVATION_BOUNDARY_EVENT_TYPES = _TERMINAL_EVENT_TYPES | frozenset(
    {ExecutionEventType.EXECUTION_RECOVERY_REQUIRED.value}
)
_OBSERVATION_BOUNDARY_STATUSES = frozenset(
    {
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.RECOVERY_REQUIRED,
    }
)
_SHARED_PRODUCER_STATUSES = frozenset(
    {ExecutionStatus.STARTED, ExecutionStatus.CANCELLING, ExecutionStatus.FINALIZING}
)


_BOUNDARY_METADATA_FIELDS = {
    ExecutionEventType.TOOL_CALL_STARTED.value: frozenset(
        {"agent_run_seq", "call_id", "tool_name", "tool_position", "tool_model_request_seq",
         "arguments_digest"}
    ),
    ExecutionEventType.TOOL_CALL_FINISHED.value: frozenset(
        {
            "agent_run_seq",
            "call_id",
            "tool_name",
            "tool_position",
            "tool_model_request_seq",
            "tool_elapsed_ms",
            "result_digest",
            "status",
            "error_code",
        }
    ),
    ExecutionEventType.ASSISTANT_PART_COMPLETED.value: frozenset(
        {
            "agent_run_seq",
            "message_seq",
            "model_request_seq",
            "stream_attempt_seq",
            "part_index",
            "part_type",
            "thinking_elapsed_ms",
            "digest",
            "characters",
        }
    ),
}


def project_event_payload(
    event_type: str, payload: JsonValue, *, include_content: bool, include_output_preview: bool = False
) -> JsonValue:
    if event_type == ExecutionDeltaType.ASSISTANT_OUTPUT_PREVIEW.value:
        if not include_output_preview:
            return {}
        if not isinstance(payload, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_event_projection", "reason": "output_preview_payload_not_mapping"},
            )
        fields = {"text", "preview_field", "preview_seq", "agent_run_seq", "model_request_seq",
                  "stream_attempt_seq", "part_index", "part_start", "stream_truncated"}
        return {key: value for key, value in payload.items() if key in fields}
    if include_content:
        return payload
    if event_type in {
        ExecutionEventType.MODEL_REQUEST_STARTED.value,
        ExecutionEventType.MODEL_REQUEST_FINISHED.value,
        ExecutionEventType.MODEL_ATTEMPT_STARTED.value,
        ExecutionEventType.MODEL_ATTEMPT_FINISHED.value,
    }:
        if not isinstance(payload, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_event_projection", "reason": "model_event_payload_not_mapping"},
            )
        return dict(payload)
    fields = _BOUNDARY_METADATA_FIELDS.get(event_type)
    if fields is None:
        return {}
    if not isinstance(payload, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_event_projection", "reason": "event_payload_not_mapping"},
        )
    return {key: value for key, value in payload.items() if key in fields}


@dataclass(frozen=True, slots=True)
class ExecutionDelta:
    execution_id: str
    event_type: ExecutionDeltaType
    content: str
    stream_truncated: bool = False
    start_offset: int = 0
    position: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if self.position is not None:
            if not isinstance(self.position, Mapping) or any(
                key not in {"agent_run_seq", "model_request_seq", "stream_attempt_seq", "part_index", "part_start", "preview_field", "preview_seq"}
                or (not isinstance(value, str) or not value if key == "preview_field" else
                    type(value) is not bool if key == "part_start" else
                    type(value) is not int or value < (0 if key == "part_index" else 1))
                for key, value in self.position.items()
            ):
                raise ValueError("stream delta position is invalid")
            if ({"preview_field", "preview_seq"} & self.position.keys()
                    and self.event_type is not ExecutionDeltaType.ASSISTANT_OUTPUT_PREVIEW):
                raise ValueError("preview metadata requires an output preview")
            object.__setattr__(self, "position", dict(self.position))

    @property
    def preview_span(self) -> int:
        """Opaque preview position: empty part starts occupy one marker slot."""
        if self.event_type is ExecutionDeltaType.ASSISTANT_OUTPUT_PREVIEW:
            return 1
        return len(self.content) or int(bool(self.position and self.position.get("part_start")))


@dataclass(slots=True)
class _LiveEvent:
    execution_id: str
    event_type: str
    payload: JsonValue
    durable_seq: int | None = None



@dataclass(frozen=True, slots=True)
class _LiveReplayRequired:
    execution_id: str
    discard_uncommitted: bool = False


@dataclass(slots=True)
class _PreparedStreamLease:
    execution_id: str
    base_event_seq: int | None = None


_OrderedItem = ExecutionDelta | _LiveEvent | _LiveReplayRequired



class _LiveSubscription:
    def __init__(
        self,
        broker: "LiveExecutionEventBroker",
        execution_id: str,
        max_bytes: int,
    ) -> None:
        self._broker = broker
        self._execution_id = execution_id
        self._queue: deque[_OrderedItem] = deque()
        self._max_bytes = max_bytes
        self._queue_bytes = 0
        self._truncated_pending = False
        self._replay_required = False
        self._wakeup = asyncio.Event()
        self._completed = False
        self._closed = False

    def __aiter__(self) -> "_LiveSubscription":
        return self

    async def __anext__(self) -> _OrderedItem:
        while True:
            if self._queue:
                value = self._queue.popleft()
                self._queue_bytes -= _live_item_size(value)
                return value
            if self._closed or self._completed:
                raise StopAsyncIteration
            self._wakeup.clear()
            if self._queue or self._completed or self._closed:
                continue
            await self._wakeup.wait()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._broker._remove_subscription(self._execution_id, self)

    @property
    def replay_required(self) -> bool:
        return self._replay_required

    def put_delta(self, value: ExecutionDelta) -> bool:
        if self._closed or self._replay_required:
            return False
        value = _bounded_delta(value, self._max_bytes)
        if not value.preview_span:
            self._truncated_pending = True
            return False
        value_size = len(value.content.encode("utf-8"))
        while len(self._queue) >= _QUEUE_LIMIT or self._queue_bytes + value_size > self._max_bytes:
            if not self._drop_oldest_delta():
                self.require_replay()
                return False
        truncated = value.stream_truncated or self._truncated_pending
        self._truncated_pending = False
        value = replace(value, stream_truncated=truncated)
        self._queue.append(value)
        self._queue_bytes += value_size
        self._wakeup.set()
        return True

    def put_event(self, value: _LiveEvent) -> bool:
        if self._closed or self._replay_required:
            return False
        value_size = _live_item_size(value)
        while len(self._queue) >= _QUEUE_LIMIT or self._queue_bytes + value_size > self._max_bytes:
            if not self._drop_oldest_delta():
                self.require_replay()
                return False
        self._queue.append(value)
        self._queue_bytes += value_size
        self._wakeup.set()
        return True

    def require_replay(self, *, discard_uncommitted: bool = False) -> None:
        if self._closed or (self._replay_required and not discard_uncommitted):
            return
        self._queue.clear()
        self._queue_bytes = 0
        self._replay_required = True
        self._queue.append(_LiveReplayRequired(self._execution_id, discard_uncommitted))
        self._wakeup.set()

    def finish(self) -> None:
        if self._closed:
            return
        self._completed = True
        self._wakeup.set()

    def _drop_oldest_delta(self) -> bool:
        for index, value in enumerate(self._queue):
            if isinstance(value, ExecutionDelta):
                values = list(self._queue)
                removed = values.pop(index)
                self._queue = deque(values)
                self._queue_bytes -= _live_item_size(removed)
                self._truncated_pending = True
                return True
        return False




class LiveExecutionEventBroker:
    def __init__(self, *, max_bytes: int = _DEFAULT_BUFFER_BYTES, shared: SharedStreamPublisher | None = None) -> None:
        if max_bytes < 1:
            raise ValueError("live broker buffer must be positive")
        self._shared = shared
        self._max_bytes = max_bytes
        self._buffers: dict[str, deque[_OrderedItem]] = {}
        self._buffer_bytes: dict[str, int] = {}
        self._truncated: set[str] = set()
        self._last_type: dict[str, ExecutionDeltaType] = {}
        self._preview_epochs: dict[str, str] = {}
        self._preview_offsets: dict[str, int] = {}
        self._subscriptions: dict[str, set[_LiveSubscription]] = {}
        self._activity: dict[str, asyncio.Event] = {}
        self._activity_waiters: dict[asyncio.Event, int] = {}
        self._completed: set[str] = set()
        self._base_event_seqs: dict[str, int] = {}
        self._prepared: dict[str, _PreparedStreamLease] = {}
        self._replay_required: set[str] = set()
        self._pending_event_counts: dict[str, int] = {}

    @property
    def shared(self) -> SharedStreamPublisher | None:
        return self._shared

    def admit_shared_producer(
        self, execution_id: str, generation: int, claim: str, *, durable_seq: int = 0,
    ) -> None:
        if self._shared is not None:
            self._shared.admit(execution_id, generation, claim, durable_seq=durable_seq)

    async def close_shared(self) -> None:
        if self._shared is not None:
            await self._shared.close()

    def register_local_producer(self, execution_id: str, base_event_seq: int) -> None:
        if base_event_seq < 0:
            raise ValueError("local stream base sequence cannot be negative")
        previous = self._base_event_seqs.get(execution_id)
        if previous is not None:
            if previous != base_event_seq:
                raise RuntimeError("local stream base sequence changed")
            return
        self._base_event_seqs[execution_id] = base_event_seq
        self._preview_epochs.setdefault(execution_id, "local:" + uuid.uuid4().hex)
        lease = self._prepared.get(execution_id)
        if lease is not None:
            lease.base_event_seq = base_event_seq
        _logger.debug(
            "local event producer registered: execution=%s base_event_seq=%s",
            execution_id,
            base_event_seq,
        )
        self._signal(execution_id)

    def preview_epoch(self, execution_id: str) -> str:
        return self._preview_epochs[execution_id]

    def can_resume_preview(self, execution_id: str, position: tuple[str, int]) -> bool:
        identity, offset = position
        if identity != self._preview_epochs.get(execution_id):
            return False
        head = self._preview_offsets.get(execution_id, 0)
        if offset > head:
            return False
        for item in self._buffers.get(execution_id, ()):
            if not isinstance(item, ExecutionDelta):
                continue
            end = item.start_offset + item.preview_span
            if end <= offset:
                continue
            if item.start_offset > offset:
                return False
            offset = end
        return offset == head

    def base_event_seq(self, execution_id: str) -> int | None:
        return self._base_event_seqs.get(execution_id)

    def publish(self, delta: ExecutionDelta) -> None:
        if (self._shared is not None and delta.preview_span
                and delta.event_type is not ExecutionDeltaType.ASSISTANT_OUTPUT_PREVIEW):
            self._shared.delta(delta.execution_id, delta.event_type, delta.content, delta.stream_truncated, delta.position)
        if not delta.preview_span:
            return
        if delta.execution_id in self._replay_required:
            self._truncated.add(delta.execution_id)
            return
        start = self._preview_offsets.get(delta.execution_id, 0)
        self._preview_offsets[delta.execution_id] = start + delta.preview_span
        delta = replace(delta, start_offset=start)
        delta = _bounded_delta(delta, self._max_bytes)
        if not delta.preview_span:
            self._truncated.add(delta.execution_id)
            self._signal(delta.execution_id)
            return
        execution_id = delta.execution_id
        buffer = self._buffers.setdefault(execution_id, deque())
        size = len(delta.content.encode("utf-8"))
        if (self._last_type.get(execution_id) is delta.event_type and buffer
                and isinstance(buffer[-1], ExecutionDelta)
                and buffer[-1].position == delta.position
                and not (delta.position and delta.position.get("part_start"))
                and buffer[-1].start_offset + buffer[-1].preview_span == delta.start_offset):
            previous = buffer.pop()
            if not isinstance(previous, ExecutionDelta):
                raise RuntimeError("live broker delta ordering is corrupt")
            merged = _bounded_delta(
                ExecutionDelta(
                    execution_id,
                    delta.event_type,
                    previous.content + delta.content,
                    previous.stream_truncated
                    or delta.stream_truncated
                    or execution_id in self._truncated,
                    previous.start_offset,
                    delta.position,
                ),
                self._max_bytes,
            )
            buffer.append(merged)
            self._buffer_bytes[execution_id] += (
                len(merged.content.encode("utf-8"))
                - len(previous.content.encode("utf-8"))
            )
        else:
            buffer.append(
                ExecutionDelta(
                    execution_id,
                    delta.event_type,
                    delta.content,
                    delta.stream_truncated or execution_id in self._truncated,
                    delta.start_offset,
                    delta.position,
                )
            )
            self._buffer_bytes[execution_id] = self._buffer_bytes.get(execution_id, 0) + size
        self._last_type[execution_id] = delta.event_type
        while len(buffer) > _QUEUE_LIMIT or self._buffer_bytes[execution_id] > self._max_bytes:
            if not self._drop_oldest_delta(buffer, execution_id):
                self._require_replay(execution_id)
                return
        published = ExecutionDelta(
            execution_id,
            delta.event_type,
            delta.content,
            delta.stream_truncated or execution_id in self._truncated,
            delta.start_offset,
            delta.position,
        )
        for subscription in tuple(self._subscriptions.get(execution_id, ())):
            subscription.put_delta(published)
        self._signal(execution_id)

    def publish_event(
        self,
        execution_id: str,
        event_type: str,
        payload: JsonValue,
        *,
        durable_seq: int | None,
    ) -> None:
        event_name = str(event_type)
        if not isinstance(event_type, str) or not event_name:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if execution_id not in self._base_event_seqs:
            return
        if durable_seq is None:
            self._pending_event_counts[execution_id] = (
                self._pending_event_counts.get(execution_id, 0) + 1
            )
        elif durable_seq < 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "live_event_publication", "reason": "durable_sequence_invalid"},
            )

        if execution_id in self._replay_required:
            if durable_seq is not None:
                self._signal(execution_id)
            return

        buffer = self._buffers.setdefault(execution_id, deque())
        if durable_seq is not None:
            for previous in buffer:
                if (
                    isinstance(previous, _LiveEvent)
                    and previous.durable_seq == durable_seq
                ):
                    if previous.event_type != event_name or previous.payload != payload:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "live_durable_event_dedupe",
                                "execution_id": execution_id,
                                "durable_seq": durable_seq,
                            },
                        )
                    return

        if self._shared is not None:
            self._shared.event(execution_id, event_name, payload, durable_seq)
        event = _LiveEvent(execution_id, event_name, payload, durable_seq)
        value_size = _live_item_size(event)
        self._buffer_bytes.setdefault(execution_id, 0)
        while (
            len(buffer) >= _QUEUE_LIMIT
            or self._buffer_bytes[execution_id] + value_size > self._max_bytes
        ):
            if not self._drop_oldest_delta(buffer, execution_id):
                self._require_replay(execution_id)
                return
        buffer.append(event)
        self._buffer_bytes[execution_id] += value_size
        self._last_type.pop(execution_id, None)
        for subscription in tuple(self._subscriptions.get(execution_id, ())):
            subscription.put_event(event)
        self._signal(execution_id)

    def confirm_events(
        self,
        execution_id: str,
        *,
        first_event_seq: int,
        count: int,
    ) -> None:
        if count < 0 or first_event_seq < 1:
            raise ValueError("durable event confirmation range is invalid")
        if count == 0 or execution_id not in self._base_event_seqs:
            return
        pending = self._pending_event_counts.get(execution_id, 0)
        if count > pending:
            raise RuntimeError("live event confirmation does not match pending audit")
        remaining = pending - count
        if remaining:
            self._pending_event_counts[execution_id] = remaining
        else:
            self._pending_event_counts.pop(execution_id, None)
        if execution_id not in self._replay_required:
            sequence = first_event_seq
            confirmed = 0
            for value in self._buffers.get(execution_id, ()):
                if not isinstance(value, _LiveEvent) or value.durable_seq is not None:
                    continue
                value.durable_seq = sequence
                if self._shared is not None:
                    self._shared.event(execution_id, value.event_type, value.payload, sequence)
                sequence += 1
                confirmed += 1
                if confirmed == count:
                    break
            if confirmed != count:
                raise RuntimeError("live event confirmation does not match pending audit")
        self._signal(execution_id)

    def subscribe(self, execution_id: str) -> _LiveSubscription:
        subscription = _LiveSubscription(self, execution_id, self._max_bytes)
        self._subscriptions.setdefault(execution_id, set()).add(subscription)
        self._fill_subscription(subscription, execution_id)
        if execution_id in self._completed:
            subscription.finish()
        return subscription

    def prepare_local_producer(self, execution_id: str) -> None:
        if execution_id in self._prepared:
            return
        self._prepared[execution_id] = _PreparedStreamLease(execution_id)
        _logger.debug("local event stream prepared: execution=%s", execution_id)

    def claim_local_producer(self, execution_id: str) -> "_LiveSubscription | None":
        lease = self._prepared.get(execution_id)
        if lease is None:
            return None
        if lease.base_event_seq is None:
            raise AIError(ErrorCode.EXECUTION_NOT_READY)
        self._prepared.pop(execution_id, None)
        subscription = _LiveSubscription(self, execution_id, self._max_bytes)
        self._subscriptions.setdefault(execution_id, set()).add(subscription)
        self._fill_subscription(subscription, execution_id)
        if execution_id in self._completed:
            subscription.finish()
        return subscription

    def abandon_prepared_local_producer(self, execution_id: str) -> None:
        lease = self._prepared.pop(execution_id, None)
        if lease is None:
            return
        if lease.base_event_seq is None:
            self._release_execution(execution_id)
        elif (
            execution_id in self._completed
            and not self._subscriptions.get(execution_id)
        ):
            self._release_execution(execution_id)
        else:
            self._signal(execution_id)
        _logger.debug(
            "local event stream lease abandoned: execution=%s base_event_seq=%s",
            execution_id,
            lease.base_event_seq,
        )

    def is_local_producer(self, execution_id: str) -> bool:
        return execution_id in self._base_event_seqs

    def is_completed(self, execution_id: str) -> bool:
        return execution_id in self._completed

    def reset_completed_local_producer(self, execution_id: str) -> None:
        if execution_id not in self._completed:
            return
        subscriptions = tuple(self._subscriptions.pop(execution_id, ()))
        for subscription in subscriptions:
            subscription.finish()
        self._release_execution(execution_id)

    async def wait_for_activity(self, execution_id: str) -> None:
        event = self._activity.setdefault(execution_id, asyncio.Event())
        self._activity_waiters[event] = self._activity_waiters.get(event, 0) + 1
        try:
            await event.wait()
            event.clear()
        finally:
            remaining = self._activity_waiters[event] - 1
            if remaining:
                self._activity_waiters[event] = remaining
            else:
                self._activity_waiters.pop(event)
                if not self.is_local_producer(execution_id) and self._activity.get(execution_id) is event:
                    self._activity.pop(execution_id)

    def complete(self, execution_id: str) -> None:
        if self._shared is not None:
            self._shared.complete(execution_id)
        self._completed.add(execution_id)
        subscriptions = tuple(self._subscriptions.get(execution_id, ()))
        for subscription in subscriptions:
            subscription.finish()
        self._signal(execution_id)
        if not subscriptions and execution_id not in self._prepared:
            self._release_execution(execution_id)

    def handoff(self, execution_id: str) -> None:
        """Continue observers from durable truth after this producer loses its claim."""
        if self._shared is not None:
            self._shared.handoff(execution_id)
        for subscription in tuple(self._subscriptions.pop(execution_id, ())):
            subscription.require_replay(discard_uncommitted=True)
            subscription.finish()
        self._signal(execution_id)
        self._release_execution(execution_id)

    def _signal(self, execution_id: str) -> None:
        self._activity.setdefault(execution_id, asyncio.Event()).set()

    def _remove_subscription(self, execution_id: str, subscription: _LiveSubscription) -> None:
        values = self._subscriptions.get(execution_id)
        if values is not None:
            values.discard(subscription)
            if not values:
                self._subscriptions.pop(execution_id, None)
                if execution_id in self._completed:
                    self._release_execution(execution_id)

    def _fill_subscription(self, subscription: _LiveSubscription, execution_id: str) -> None:
        if execution_id in self._replay_required:
            subscription.require_replay()
            return
        for item in self._buffers.get(execution_id, ()):
            if isinstance(item, ExecutionDelta):
                subscription.put_delta(
                    ExecutionDelta(
                        item.execution_id,
                        item.event_type,
                        item.content,
                        item.stream_truncated or execution_id in self._truncated,
                        item.start_offset,
                        item.position,
                    )
                )
            elif isinstance(item, _LiveEvent):
                subscription.put_event(item)
            else:
                raise RuntimeError("live broker replay marker leaked into retained buffer")

    def _drop_oldest_delta(self, buffer: deque[_OrderedItem], execution_id: str) -> bool:
        for index, value in enumerate(buffer):
            if isinstance(value, ExecutionDelta):
                values = list(buffer)
                removed = values.pop(index)
                buffer.clear()
                buffer.extend(values)
                self._buffer_bytes[execution_id] -= _live_item_size(removed)
                self._truncated.add(execution_id)
                return True
        return False

    def _require_replay(self, execution_id: str) -> None:
        if execution_id in self._replay_required:
            return
        self._replay_required.add(execution_id)
        if self._shared is not None:
            self._shared.handoff(execution_id)
        self._buffers.pop(execution_id, None)
        self._buffer_bytes.pop(execution_id, None)
        self._last_type.pop(execution_id, None)
        self._truncated.add(execution_id)
        for subscription in tuple(self._subscriptions.get(execution_id, ())):
            subscription.require_replay()
        self._signal(execution_id)

    def _release_execution(self, execution_id: str) -> None:
        self._buffers.pop(execution_id, None)
        self._buffer_bytes.pop(execution_id, None)
        self._truncated.discard(execution_id)
        self._last_type.pop(execution_id, None)
        self._completed.discard(execution_id)
        self._base_event_seqs.pop(execution_id, None)
        self._preview_epochs.pop(execution_id, None)
        self._preview_offsets.pop(execution_id, None)
        activity = self._activity.pop(execution_id, None)
        if activity is not None:
            activity.set()
        self._prepared.pop(execution_id, None)
        self._replay_required.discard(execution_id)
        self._pending_event_counts.pop(execution_id, None)


def _live_item_size(value: _OrderedItem) -> int:
    if isinstance(value, ExecutionDelta):
        return len(value.content.encode("utf-8"))
    if isinstance(value, _LiveEvent):
        return (
            len(value.execution_id.encode("utf-8"))
            + len(value.event_type.encode("utf-8"))
            + len(canonical_json_bytes(value.payload))
            + 32
        )
    return 0


def _bounded_delta(delta: ExecutionDelta, max_bytes: int) -> ExecutionDelta:
    content = delta.content
    if len(content.encode("utf-8")) <= max_bytes:
        return delta
    parts: list[str] = []
    size = 0
    for character in content:
        character_size = len(character.encode("utf-8"))
        if size + character_size > max_bytes:
            break
        parts.append(character)
        size += character_size
    return replace(delta, content="".join(parts), stream_truncated=True)


class _ExecutionWorkerFailureProbe(Protocol):
    def __call__(self, execution_id: str, *, tenant_id: str) -> AIError | None: ...


async def _iterate_live(
    subscription: _LiveSubscription,
) -> AsyncIterator[_OrderedItem]:
    try:
        async for item in subscription:
            yield item
    except asyncio.CancelledError:
        raise
    except AIError:
        raise
    except Exception as error:
        raise ExecutionStreamFailure(error) from error


async def _close_live(subscription: _LiveSubscription) -> None:
    try:
        await subscription.close()
    except asyncio.CancelledError:
        raise
    except AIError:
        raise
    except Exception as error:
        raise ExecutionStreamFailure(error) from error


async def _wait_live_activity(
    broker: LiveExecutionEventBroker,
    execution_id: str,
    *,
    timeout: float,
) -> None:
    try:
        await asyncio.wait_for(
            broker.wait_for_activity(execution_id),
            timeout=timeout,
        )
    except (asyncio.CancelledError, asyncio.TimeoutError):
        raise
    except AIError:
        raise
    except Exception as error:
        raise ExecutionStreamFailure(error) from error


@dataclass(slots=True)
class _SharedRead:
    task: asyncio.Task[StreamBatch]
    readers: int = 0


@dataclass(slots=True)
class _ObservationAuthority:
    task: asyncio.Task[bool]
    checked_at: float
    readers: int = 0


class DefaultEventService:
    """Read durable events and merge them with ephemeral live deltas."""

    def __init__(
        self,
        executions: ExecutionRepository,
        events: EventRepository,
        authorization: AuthorizationPolicy,
        worker_failure: _ExecutionWorkerFailureProbe,
        live_broker: LiveExecutionEventBroker | None = None,
        *,
        pending_execution: Callable[..., Awaitable[ExecutionRecord | None]] | None = None,
        pending_stream: Callable[..., Awaitable[tuple[ExecutionRecord, int, str] | None]] | None = None,
        local_admission: Callable[[str], Awaitable[object] | None] | None = None,
    ) -> None:
        self._executions = executions
        self._events = events
        self._authorization = authorization
        self._worker_failure = worker_failure
        self._live = live_broker or LiveExecutionEventBroker()
        self._pending_execution = pending_execution
        self._pending_stream = pending_stream
        self._local_admission = local_admission
        self._shared_reads: dict[tuple[bytes, int], _SharedRead] = {}
        self._observation_authority: OrderedDict[bytes, _ObservationAuthority] = OrderedDict()

    def has_local_producer(self, execution_id: str) -> bool:
        """Report current local admission or live production without granting access."""
        return self._pending_local_admission(execution_id) is not None or (
            self._live.is_local_producer(execution_id) and not self._live.is_completed(execution_id)
        )

    def _pending_local_admission(self, execution_id: str) -> Awaitable[object] | None:
        return None if self._local_admission is None else self._local_admission(execution_id)

    async def authorize_read(self, execution_id: str, *, principal: Principal) -> None:
        """Authorize event observation without opening a stream or reading its records."""
        await self._authorize_read(execution_id, principal)

    async def _read_shared_batch(
        self, backend: StreamBackend, key: bytes, after: int, *, wait_seconds: float,
    ) -> StreamBatch:
        # A generation key and position describe the same opaque batch, not
        # the reader's authorization, durable cursor or acknowledged output.
        identity = (key, after)
        read = self._shared_reads.get(identity)
        joined = read is not None
        if read is None:
            async def fetch() -> StreamBatch:
                # The backend's healthy long-poll expiry must get a scheduling
                # turn before a stalled call is treated as transport loss.
                async with asyncio.timeout(wait_seconds + 1.0):
                    return await backend.read_stream(key, after, limit=100, wait_seconds=wait_seconds)

            read = _SharedRead(asyncio.create_task(fetch()))
            self._shared_reads[identity] = read
        read.readers += 1
        try:
            if joined:
                done, _ = await asyncio.wait((read.task,), timeout=wait_seconds)
                if not done:
                    # This subscriber must recheck authority sooner than the
                    # shared read completes. It has not observed a transport gap.
                    return StreamBatch((), gap=False, sealed=False)
            return await asyncio.shield(read.task)
        finally:
            read.readers -= 1
            if not read.readers:
                del self._shared_reads[identity]
                if not read.task.done():
                    read.task.cancel()
                await asyncio.gather(read.task, return_exceptions=True)

    async def _observation_authority_deadline(
        self, key: bytes, execution_id: str, *, tenant_id: str, generation: int, claim: str,
    ) -> float | None:
        now = asyncio.get_running_loop().time()
        check = self._observation_authority.get(key)
        if check is None or (check.task.done() and now - check.checked_at >= OBSERVATION_TIMEOUT / 2):
            check = _ObservationAuthority(asyncio.create_task(self._shared_owner_matches(
                execution_id, tenant_id=tenant_id, generation=generation, claim=claim,
            )), now)
            self._observation_authority[key] = check
        self._observation_authority.move_to_end(key)
        if len(self._observation_authority) > _QUEUE_LIMIT:
            self._observation_authority.popitem(last=False)
        check.readers += 1
        try:
            if not await asyncio.shield(check.task):
                return None
            return check.checked_at + OBSERVATION_TIMEOUT
        finally:
            check.readers -= 1
            if not check.readers and (not check.task.done() or check.task.cancelled() or check.task.exception()):
                if self._observation_authority.get(key) is check:
                    del self._observation_authority[key]
                if not check.task.done():
                    check.task.cancel()
                    await asyncio.gather(check.task, return_exceptions=True)

    @property
    def live_broker(self) -> LiveExecutionEventBroker:
        return self._live

    async def list(self, execution_id: str, *, principal: Principal, after_event_seq: int = 0, limit: int = 100) -> Page[ExecutionEvent]:
        await self._authorize_read(execution_id, principal)
        return await self._read_durable(
            execution_id,
            tenant_id=principal.tenant_id,
            after_event_seq=after_event_seq,
            limit=limit,
        )

    async def stream(
        self,
        execution_id: str,
        *,
        principal: Principal,
        after_event_seq: int = 0,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        pending_observed = await self._authorize_read(execution_id, principal)
        if local_execution_stream_requested() and not self._live.is_local_producer(execution_id):
            admission = self._pending_local_admission(execution_id)
            if admission is not None:
                await asyncio.shield(admission)
            if not self._live.is_local_producer(execution_id):
                return
        try:
            live = self._live.claim_local_producer(execution_id)
        except AIError:
            raise
        except Exception as error:
            raise ExecutionStreamFailure(error) from error
        async with aclosing(self._stream_with_live(
            execution_id,
            principal=principal,
            after_event_seq=after_event_seq,
            live=live,
            authorized=True,
            pending_observed=pending_observed,
        )) as stream:
            async for event in stream:
                yield event


    async def _stream_with_live(
        self,
        execution_id: str,
        *,
        principal: Principal,
        after_event_seq: int,
        live: "_LiveSubscription | None" = None,
        authorized: bool = False,
        pending_observed: bool = False,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        if not authorized:
            pending_observed = await self._authorize_read(execution_id, principal)
        try:
            is_local_producer = self._live.is_local_producer(execution_id)
        except AIError:
            raise
        except Exception as error:
            raise ExecutionStreamFailure(error) from error
        if not is_local_producer and local_execution_stream_requested():
            return
        if not is_local_producer and self._live.shared is not None and shared_stream_requested():
            async with aclosing(self._stream_shared(
                execution_id, principal=principal, after_event_seq=after_event_seq,
                pending_observed=pending_observed,
            )) as shared_stream:
                async for event in shared_stream:
                    yield event
            return
        if not is_local_producer:
            async with aclosing(self._stream_durable(
                execution_id,
                tenant_id=principal.tenant_id,
                after_event_seq=after_event_seq,
                principal=principal,
                pending_observed=pending_observed,
            )) as stream:
                async for event in stream:
                    yield event
            return

        try:
            base_event_seq = self._live.base_event_seq(execution_id)
        except AIError:
            raise
        except Exception as error:
            raise ExecutionStreamFailure(error) from error
        if base_event_seq is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "live_event_replay", "reason": "durable_base_sequence_missing"},
            )
        if live is None:
            try:
                live = self._live.subscribe(execution_id)
            except AIError:
                raise
            except Exception as error:
                raise ExecutionStreamFailure(error) from error
        cursor = after_event_seq
        stream_error: BaseException | None = None
        try:
            preview_epoch = self._live.preview_epoch(execution_id)
            resumed_preview = shared_stream_position(execution_id)
            preview_offset = 0
            preview_reset = False
            if resumed_preview is not None and self._live.can_resume_preview(execution_id, resumed_preview):
                preview_offset = resumed_preview[1]
            elif resumed_preview is not None:
                preview_reset = True
                yield SharedStreamEvent(
                    execution_id, None, "STREAM_RESET", {"stream_truncated": True}, ("", 0),
                )
            while cursor < base_event_seq:
                page = await self._read_durable(
                    execution_id,
                    tenant_id=principal.tenant_id,
                    after_event_seq=cursor,
                    limit=min(200, base_event_seq - cursor),
                )
                items = tuple(item for item in page.items if item.event_seq <= base_event_seq)
                if not items:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "live_event_replay", "reason": "durable_replay_page_empty"},
                    )
                for event in items:
                    if event.event_seq != cursor + 1:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "live_event_replay", "reason": "durable_sequence_gap"},
                        )
                    cursor = event.event_seq
                    yield ExecutionStreamEvent(
                        event.execution_id,
                        event.event_seq,
                        event.event_type,
                        event.payload,
                    )
                    if event.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                        return

            replay_cursor = after_event_seq if after_event_seq > base_event_seq else None
            ephemeral_semantic_count = 0
            poll_backoff = 1.0
            async for item in _iterate_live(live):
                if isinstance(item, _LiveReplayRequired):
                    if preview_offset:
                        yield SharedStreamEvent(
                            execution_id, None, "STREAM_RESET", {"stream_truncated": True}, ("", 0),
                        )
                    await _close_live(live)
                    if item.discard_uncommitted:
                        ephemeral_semantic_count = 0
                    skipped = 0
                    async for event in self._stream_durable(
                        execution_id,
                        tenant_id=principal.tenant_id,
                        after_event_seq=cursor,
                    ):
                        if skipped < ephemeral_semantic_count:
                            skipped += 1
                            continue
                        yield event
                    if skipped != ephemeral_semantic_count:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "live_event_replay", "reason": "ephemeral_replay_count_mismatch"},
                        )
                    return
                if replay_cursor is not None:
                    if isinstance(item, ExecutionDelta):
                        poll_backoff = 1.0
                        preview_offset = max(preview_offset, item.start_offset + item.preview_span)
                        continue
                    while item.durable_seq is None:
                        if live.replay_required:
                            await _close_live(live)
                            async for event in self._stream_durable(
                                execution_id,
                                tenant_id=principal.tenant_id,
                                after_event_seq=cursor,
                            ):
                                yield event
                            return
                        if self._live.is_completed(execution_id):
                            await _close_live(live)
                            async for event in self._stream_durable(
                                execution_id,
                                tenant_id=principal.tenant_id,
                                after_event_seq=cursor,
                            ):
                                yield event
                            return
                        try:
                            await _wait_live_activity(
                                self._live,
                                execution_id,
                                timeout=poll_backoff,
                            )
                        except asyncio.TimeoutError:
                            poll_backoff = min(30.0, poll_backoff * 2)
                        else:
                            poll_backoff = 1.0
                    poll_backoff = 1.0
                    if item.durable_seq <= replay_cursor:
                        if item.event_type in _TERMINAL_EVENT_TYPES:
                            return
                        if item.durable_seq == replay_cursor:
                            replay_cursor = None
                        continue
                    async for event in self._catch_up_live_gap(
                        execution_id, principal.tenant_id, item, after_event_seq=cursor,
                    ):
                        yield event
                        if event.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                            return
                    cursor = item.durable_seq
                    ephemeral_semantic_count = 0
                    replay_cursor = None
                    continue
                if isinstance(item, ExecutionDelta):
                    poll_backoff = 1.0
                    end = item.start_offset + item.preview_span
                    if end <= preview_offset:
                        continue
                    if item.start_offset > preview_offset and not preview_reset:
                        yield SharedStreamEvent(
                            execution_id, None, "STREAM_RESET", {"stream_truncated": True}, ("", 0),
                        )
                    skipped = max(0, preview_offset - item.start_offset)
                    text = item.content[skipped:]
                    position = dict(item.position or {})
                    if skipped and "part_start" in position:
                        position["part_start"] = False
                    preview_offset = end
                    preview_reset = False
                    yield SharedStreamEvent(
                        item.execution_id,
                        None,
                        item.event_type,
                        {"text": text, "stream_truncated": item.stream_truncated, **position},
                        (preview_epoch, preview_offset),
                    )
                    continue
                if item.durable_seq is None:
                    ephemeral_semantic_count += 1
                    yield ExecutionStreamEvent(
                        item.execution_id,
                        None,
                        item.event_type,
                        item.payload,
                    )
                    continue
                poll_backoff = 1.0
                if item.durable_seq <= after_event_seq:
                    if item.event_type in _TERMINAL_EVENT_TYPES:
                        return
                    continue
                expected_event_seq = cursor + ephemeral_semantic_count + 1
                if item.durable_seq != expected_event_seq:
                    if item.durable_seq < expected_event_seq:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "live_event_replay", "reason": "live_durable_sequence_regressed"},
                        )
                    async for event in self._catch_up_live_gap(
                        execution_id, principal.tenant_id, item, after_event_seq=cursor,
                    ):
                        yield event
                        if event.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                            return
                    cursor = item.durable_seq
                    ephemeral_semantic_count = 0
                    continue
                cursor = item.durable_seq
                ephemeral_semantic_count = 0
                yield ExecutionStreamEvent(
                    item.execution_id,
                    item.durable_seq,
                    item.event_type,
                    item.payload,
                )
                if item.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                    return
        except BaseException as error:
            stream_error = error
            raise
        finally:
            async def cleanup() -> None:
                if stream_error is None:
                    await _close_live(live)
                else:
                    try:
                        await live.close()
                    except AIError:
                        if isinstance(stream_error, (ExecutionStreamFailure, GeneratorExit)) or is_observation_cleanup(stream_error):
                            raise
                    except Exception as error:
                        if isinstance(stream_error, GeneratorExit) or is_observation_cleanup(stream_error):
                            raise ExecutionStreamFailure(error) from error

            await await_stream_cleanup(cleanup(), stream_error)

        failure = self._worker_failure(execution_id, tenant_id=principal.tenant_id)
        if failure is not None:
            raise failure
        execution = await self._executions.get(
            execution_id,
            tenant_id=principal.tenant_id,
        )
        if execution is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "live_event_replay", "reason": "execution_readback_missing"},
            )
        if execution.status in _OBSERVATION_BOUNDARY_STATUSES:
            if cursor >= execution.event_seq:
                return
            skipped = 0
            async for event in self._stream_durable(
                execution_id,
                tenant_id=principal.tenant_id,
                after_event_seq=cursor,
            ):
                if skipped < ephemeral_semantic_count:
                    skipped += 1
                    continue
                yield event
            if skipped != ephemeral_semantic_count:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "live_event_replay", "reason": "terminal_ephemeral_count_mismatch"},
                )
            return
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "live_event_replay", "reason": "live_stream_closed_before_observation_boundary"},
        )

    async def _catch_up_live_gap(
        self, execution_id: str, tenant_id: str,
        item: _LiveEvent, *, after_event_seq: int,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        if item.durable_seq is None or item.durable_seq <= after_event_seq:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "live_gap_replay", "reason": "target_sequence_invalid"},
            )
        confirmed = await self._read_durable(
            execution_id, tenant_id=tenant_id, after_event_seq=item.durable_seq - 1, limit=1,
        )
        if confirmed.items != (ExecutionEvent(
            execution_id, item.durable_seq, item.event_type, item.payload,
        ),):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "live_gap_replay", "reason": "durable_event_does_not_match_live_receipt"},
            )
        # Catch up through this confirmed event without dropping future live deltas.
        # Previously delivered provisional events may be delivered again.
        cursor = after_event_seq
        while cursor < item.durable_seq:
            page = await self._read_durable(
                execution_id, tenant_id=tenant_id, after_event_seq=cursor,
                limit=min(200, item.durable_seq - cursor),
            )
            if not page.items:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "live_gap_replay", "reason": "durable_gap_page_empty"},
                )
            for event in page.items:
                if (event.execution_id != execution_id or event.event_seq != cursor + 1
                        or event.event_seq > item.durable_seq):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "live_gap_replay", "reason": "durable_gap_event_owner_or_sequence_invalid"},
                    )
                cursor = event.event_seq
                yield ExecutionStreamEvent(
                    event.execution_id, event.event_seq, event.event_type, event.payload,
                )
                if event.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                    return

    async def _stream_shared(
        self, execution_id: str, *, principal: Principal, after_event_seq: int,
        initial_admission: tuple[int, str] | None = None,
        pending_observed: bool = False,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        shared = self._live.shared
        assert shared is not None
        execution = await self._executions.get(execution_id, tenant_id=principal.tenant_id)
        pending = (await self._pending_stream(execution_id, tenant_id=principal.tenant_id)
                   if execution is None and self._pending_stream is not None else None)
        pending_execution = None
        if execution is None and pending is None and self._pending_execution is not None:
            pending_execution = await self._pending_execution(execution_id, tenant_id=principal.tenant_id)
            if pending_execution is None:
                # Promotion may commit between the SQL read and pending-owner lookup.
                execution = await self._executions.get(execution_id, tenant_id=principal.tenant_id)
        pending_observed = pending_observed or pending is not None or pending_execution is not None
        cursor = after_event_seq
        resumed = shared_stream_position(execution_id)
        if (not initial_admission and resumed is None and after_event_seq == 0
                and ((execution is not None
                      and execution.status in {ExecutionStatus.PENDING_START, ExecutionStatus.STARTED}
                      and execution.producer_generation == 0 and execution.producer_claim_id is None)
                     or (pending_execution is not None and pending_execution.agent_run_seq == 0))):
            # An observer before the first admission has not lost a preview.
            async with aclosing(self._stream_durable(
                execution_id, tenant_id=principal.tenant_id, after_event_seq=0, principal=principal,
                initial_shared=True, pending_observed=pending_observed,
            )) as durable:
                async for event in durable:
                    yield event
            return
        generation = (pending[1] if pending is not None
                      else 0 if execution is None else execution.producer_generation)
        position = 0 if resumed is None else resumed[1]
        claim = (pending[2] if pending is not None
                 else None if execution is None else execution.producer_claim_id)
        key = (b"" if not claim else stream_key(
            shared.namespace, principal.tenant_id, execution_id, generation, claim,
        ))
        identity = key.hex()
        gap = ((resumed is not None and resumed[0] != identity)
               or (resumed is None and after_event_seq > 0 and not initial_admission)
               or (initial_admission is not None and initial_admission != (generation, claim)))
        if ((execution is None and pending is None)
                or (execution is not None and execution.status not in _SHARED_PRODUCER_STATUSES)
                or generation < 1 or not claim):
            gap = gap or resumed is not None or (execution is None and self._pending_stream is not None)
        else:
            loop = asyncio.get_running_loop()
            backoff = 1.0
            deadline = loop.time() + backoff
            opening_deadline = deadline
            sealed = False
            while not gap:
                remaining = max(0.0, deadline - loop.time())
                if not remaining:
                    if not await self._shared_owner_matches(
                        execution_id, tenant_id=principal.tenant_id, generation=generation, claim=claim,
                    ):
                        gap = True
                        break
                    backoff = min(30.0, backoff * 2)
                    deadline = loop.time() + backoff
                    remaining = backoff
                try:
                    batch = await self._read_shared_batch(
                        shared.backend, key, position, wait_seconds=remaining,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    gap = True
                    break
                if batch.gap:
                    if position == 0 and resumed is None and loop.time() < opening_deadline:
                        # Admission precedes the single asynchronous open; a reader never creates it.
                        await asyncio.sleep(min(0.1, max(0.0, deadline - loop.time())))
                        continue
                    gap = True
                    break
                prefetched: deque[ExecutionEvent] = deque()
                for index, (sequence, payload) in enumerate(batch.records):
                    # A consumer may pause between yields while a batch remains buffered.
                    if loop.time() >= deadline:
                        prefetched.clear()
                        if not await self._shared_owner_matches(
                            execution_id, tenant_id=principal.tenant_id, generation=generation, claim=claim,
                        ):
                            gap = True
                            break
                        backoff = min(30.0, backoff * 2)
                        deadline = loop.time() + backoff
                    if sequence != position + 1:
                        gap = True
                        break
                    try:
                        record = decode_stream_record(payload)
                    except AIError:
                        gap = True
                        break
                    position = sequence
                    kind = record["kind"]
                    if kind == "delta":
                        try:
                            delta_type = ExecutionDeltaType(record.get("type"))
                        except (TypeError, ValueError):
                            gap = True
                            break
                        if (not isinstance(record.get("text"), str)
                                or not isinstance(record.get("truncated", False), bool)):
                            gap = True
                            break
                        try:
                            delta = ExecutionDelta(
                                execution_id, delta_type, record["text"], record.get("truncated", False),
                                position=record.get("position"),
                            )
                        except (TypeError, ValueError):
                            gap = True
                            break
                        yield SharedStreamEvent(
                            execution_id, None, delta_type.value,
                            {"text": delta.content, "stream_truncated": delta.stream_truncated,
                             **(delta.position or {})},
                            (identity, position),
                        )
                    elif kind == "event":
                        target = record.get("durable")
                        if isinstance(target, bool) or not isinstance(target, int) or target < 1:
                            gap = True
                            break
                        # Only the durable owner supplies semantic facts. The log is a wakeup.
                        while cursor < target:
                            if not prefetched:
                                high_water = target
                                for offset, (next_sequence, next_payload) in enumerate(
                                    batch.records[index + 1:], start=1,
                                ):
                                    if next_sequence != sequence + offset:
                                        break
                                    try:
                                        following = decode_stream_record(next_payload)
                                    except AIError:
                                        break
                                    next_target = following.get("durable")
                                    if (following["kind"] != "event" or isinstance(next_target, bool)
                                            or not isinstance(next_target, int) or next_target < 1):
                                        break
                                    high_water = max(high_water, next_target)
                                page = await self._read_durable(
                                    execution_id, tenant_id=principal.tenant_id,
                                    after_event_seq=cursor, limit=min(200, high_water - cursor),
                                )
                                prefetched.extend(page.items)
                            if not prefetched:
                                gap = True
                                break
                            while prefetched and cursor < target:
                                event = prefetched.popleft()
                                if event.event_seq != cursor + 1:
                                    raise AIError(
                                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                                        safe_details={"phase": "shared_execution_stream", "reason": "shared_event_sequence_gap"},
                                    )
                                cursor = event.event_seq
                                yield SharedStreamEvent(
                                    execution_id, cursor, event.event_type, event.payload,
                                    (identity, position if cursor == target else position - 1),
                                )
                                if event.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                                    return
                        if gap:
                            break
                        if type(self._authorization) is TenantAuthorizationPolicy and "observation" in record:
                            observation = record["observation"]
                            if (not isinstance(observation, dict)
                                    or observation.get("kind") not in ("coverage", "model", "child")):
                                deliver_shared_observation(execution_id, (identity, position), {
                                    "kind": "gap", "producer_generation": generation,
                                })
                                continue
                            authority_deadline = await self._observation_authority_deadline(
                                key, execution_id, tenant_id=principal.tenant_id, generation=generation, claim=claim,
                            )
                            if authority_deadline is None or authority_deadline <= loop.time():
                                deliver_shared_observation(execution_id, (identity, position), {
                                    "kind": "gap", "producer_generation": generation,
                                })
                                continue
                            deliver_shared_observation(execution_id, (identity, position), {
                                **observation, "producer_generation": generation,
                                "authority_deadline": authority_deadline,
                            })
                    else:
                        gap = kind == "gap"
                        sealed = kind == "seal"
                        break
                if gap or batch.sealed or sealed:
                    break
                if not batch.records and loop.time() < deadline:
                    # A backend may return an empty batch immediately; avoid a busy loop.
                    await asyncio.sleep(min(0.01, max(0.0, deadline - loop.time())))
        if identity:
            deliver_shared_observation(execution_id, (identity, position), {
                "kind": "gap", "producer_generation": generation,
            })
        if gap:
            yield SharedStreamEvent(
                execution_id, None, "STREAM_RESET", {"stream_truncated": True}, ("", 0),
            )
        async with aclosing(self._stream_durable(
            execution_id, tenant_id=principal.tenant_id, after_event_seq=cursor,
            pending_observed=pending_observed,
        )) as durable:
            async for event in durable:
                yield event

    async def _shared_owner_matches(
        self, execution_id: str, *, tenant_id: str, generation: int, claim: str,
    ) -> bool:
        execution = await self._executions.get(execution_id, tenant_id=tenant_id)
        if execution is not None:
            return (execution.status in _SHARED_PRODUCER_STATUSES
                    and execution.producer_generation == generation and execution.producer_claim_id == claim)
        if self._pending_stream is None:
            return False
        pending = await self._pending_stream(execution_id, tenant_id=tenant_id)
        if pending is not None:
            return (pending[1], pending[2]) == (generation, claim)
        # Read SQL again so completed promotion is not mistaken for owner loss.
        execution = await self._executions.get(execution_id, tenant_id=tenant_id)
        return (execution is not None and execution.status in _SHARED_PRODUCER_STATUSES
                and execution.producer_generation == generation and execution.producer_claim_id == claim)

    async def _stream_durable(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        principal: Principal | None = None,
        initial_shared: bool = False,
        pending_observed: bool = False,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        cursor = after_event_seq
        poll_backoff = 1.0
        terminal_high_water: int | None = None
        while True:
            if local_execution_stream_requested() and not self._live.is_local_producer(execution_id):
                return
            page = await self._read_durable(
                execution_id,
                tenant_id=tenant_id,
                after_event_seq=cursor,
                limit=200,
            )
            if page.items:
                poll_backoff = 1.0
                for event in page.items:
                    if event.event_seq != cursor + 1:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "durable_execution_stream", "reason": "durable_event_sequence_gap"},
                        )
                    cursor = event.event_seq
                    yield ExecutionStreamEvent(
                        event.execution_id,
                        event.event_seq,
                        event.event_type,
                        event.payload,
                    )
                    if event.event_type in _OBSERVATION_BOUNDARY_EVENT_TYPES:
                        return
                continue
            if terminal_high_water is not None and cursor < terminal_high_water:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "durable_execution_stream", "reason": "terminal_high_water_not_reached"},
                )
            failure = self._worker_failure(execution_id, tenant_id=tenant_id)
            if failure is not None:
                raise failure
            execution = await self._executions.get(execution_id, tenant_id=tenant_id)
            pending_execution = None
            if execution is None and self._pending_execution is not None:
                pending_execution = await self._pending_execution(execution_id, tenant_id=tenant_id)
                if pending_execution is None:
                    execution = await self._executions.get(execution_id, tenant_id=tenant_id)
            if pending_execution is not None:
                pending_observed = True
            if execution is None and pending_execution is None:
                if pending_observed:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"reason": "pending_execution_unavailable"},
                    )
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "durable_execution_stream", "reason": "execution_and_pending_producer_missing"},
                )
            if execution is not None and execution.status in _OBSERVATION_BOUNDARY_STATUSES:
                if cursor >= execution.event_seq:
                    return
                # The terminal commit may have followed the preceding empty
                # page read. Re-read once before treating its tail as missing.
                terminal_high_water = execution.event_seq
                continue
            try:
                is_local_producer = self._live.is_local_producer(execution_id)
            except AIError:
                raise
            except Exception as error:
                raise ExecutionStreamFailure(error) from error
            if is_local_producer and principal is not None and not initial_shared:
                # Only an initially durable observer may attach to a later local
                # producer. Overflow and handoff replay must stay durable-only.
                async with aclosing(self._stream_with_live(
                    execution_id, principal=principal, after_event_seq=cursor,
                    authorized=True, pending_observed=pending_observed,
                )) as stream:
                    async for event in stream:
                        yield event
                return
            if principal is not None and initial_shared:
                admission = None
                if (execution is not None and execution.agent_run_seq == 1
                        and execution.status in _SHARED_PRODUCER_STATUSES
                        and execution.producer_generation > 0 and execution.producer_claim_id):
                    admission = (execution.producer_generation, execution.producer_claim_id)
                elif pending_execution is not None and self._pending_stream is not None:
                    pending = await self._pending_stream(execution_id, tenant_id=tenant_id)
                    if pending is not None:
                        admission = (pending[1], pending[2])
                if admission is not None:
                    async with aclosing(self._stream_shared(
                        execution_id, principal=principal, after_event_seq=cursor,
                        initial_admission=admission, pending_observed=pending_observed,
                    )) as stream:
                        async for event in stream:
                            yield event
                    return
            if is_local_producer or principal is not None:
                try:
                    await _wait_live_activity(
                        self._live,
                        execution_id,
                        timeout=poll_backoff,
                    )
                except asyncio.TimeoutError:
                    poll_backoff = min(30.0, poll_backoff * 2)
                else:
                    poll_backoff = 1.0
            else:
                await asyncio.sleep(poll_backoff)
                poll_backoff = min(30.0, poll_backoff * 2)

    async def _authorize_read(self, execution_id: str, principal: Principal) -> bool:
        pending = (await self._pending_execution(execution_id, tenant_id=principal.tenant_id)
                   if self._pending_execution is not None else None)
        header = (ResourceRef(
            ResourceKind.EXECUTION, execution_id, principal.tenant_id,
            owner_principal_id=pending.principal_id,
        ) if pending is not None else await self._executions.get_header(
            execution_id, tenant_id=principal.tenant_id,
        ))
        if header is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        await self._authorization.authorize(principal, AuthorizationAction.EVENT_READ, header)
        await self._authorization.authorize(principal, AuthorizationAction.EXECUTION_READ, header)
        return pending is not None

    async def _read_durable(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        limit: int,
    ) -> Page[ExecutionEvent]:
        page = await self._events.list(
            execution_id,
            tenant_id=tenant_id,
            after_event_seq=after_event_seq,
            limit=limit,
        )
        return Page(
            tuple(
                ExecutionEvent(item.execution_id, item.event_seq, item.event_type, item.payload)
                for item in page.items
            ),
            page.next_cursor,
        )


__all__ = ["DefaultEventService", "ExecutionDelta", "LiveExecutionEventBroker", "project_event_payload"]
