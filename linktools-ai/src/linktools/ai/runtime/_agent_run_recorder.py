#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent-run recording for step persistence and model interactions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from time import monotonic_ns
from typing import Protocol, cast

from pydantic_ai_harness.step_persistence import RunRecord as NativeRunRecord, StepEvent as NativeStepEvent
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    ModelResponsePart,
    ModelResponsePartDelta,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from ..core import JsonValue, canonical_json_bytes
from ..errors import AIError, ErrorCode
from ..execution import TOOL_OPERATION_ID_METADATA_KEY
from ..model import ModelClientRequest, ModelStreamAttempt
from ..persistence import MessageArchive, MessageSnapshot
from ..persistence.runs import StagedTranscript
from ..observe.journal import (
    DURATION_NS_METADATA_KEY,
    MODEL_REQUEST_SEQ_METADATA_KEY,
    REPLAYED_TOOL_CALL_INDICES_METADATA_KEY,
    MESSAGE_SEQ_METADATA_KEY,
    MODEL_USAGE_CACHE_READ_METADATA_KEY,
    MODEL_USAGE_CACHE_WRITE_METADATA_KEY,
    MODEL_USAGE_INPUT_METADATA_KEY,
    MODEL_USAGE_OUTPUT_METADATA_KEY,
    ModelRequestFact,
    await_request_handoff,
)
from ..model.messages import (
    MCP_CALL_SELECTORS_METADATA_KEY,
    THINKING_ELAPSED_MS_METADATA_KEY, THINKING_STARTED_AT_METADATA_KEY, TOOL_ARGUMENT_PREVIEWS_METADATA_KEY,
    TOOL_ELAPSED_MS_METADATA_KEY, TOOL_STARTED_AT_METADATA_KEY, freeze_model_messages, message_part_timing,
    DELEGATE_CALL_METADATA_KEY, DELEGATE_RESULT_METADATA_KEY, TOOL_DELIVERY_METADATA_KEY, delegate_result_summary, model_response_usage, tool_delivery_summary,
)
from ._run_context import RunContextProjection
from ._trace_capture import ModelInteractionCapture, TraceStagingPort
from ..persistence.contracts import LoadedModelContext
from ..session import tool_argument_preview
from ..capability import TOOL_MCP_SELECTOR_METADATA_KEY, TOOL_CLASS_METADATA_KEY, tool_argument_preview_field
from ..spec import mcp_model_tool_identity

from ..persistence.runs import RuntimeAgentRunStore, StagingAgentRunStore
from ..persistence.runs import (
    TOOL_ERROR_CODE_METADATA_KEY,
    AgentRunCheckpoint,
    StepEventType,
    AgentRunRecord,
    StepEvent,
    AgentRunStore,
)


class _RunStagingPort(Protocol):
    def stage_transcript(
        self, agent_run_id: str, transcript: StagedTranscript
    ) -> None: ...


class AgentRunRecorder:
    """Own one agent attempt's stable inputs and staged persistence facts."""

    def __init__(
        self,
        store: AgentRunStore,
        *,
        execution_id: str | None,
        agent_run_id: str,
        initial_messages: Sequence[ModelMessage] = (),
        initial_context: LoadedModelContext | None = None,
        initial_attachments: Sequence[Mapping[str, JsonValue]] = (),
        history_boundary: Callable[[], Awaitable[None]] | None = None,
        checkpoint_sink: Callable[[AgentRunCheckpoint], Awaitable[None]] | None = None,
        checkpoint_sink_accepts_frozen: bool = False,
        capture_interactions: bool = True,
        delegation_tool_names: tuple[str, ...] = (),
    ) -> None:
        if not isinstance(agent_run_id, str) or not agent_run_id:
            raise ValueError("agent_run_id is required")
        self._store = store
        self._staging_store = cast(_RunStagingPort, store)
        self._execution_id = execution_id
        self._history_boundary = history_boundary
        self._checkpoint_sink = checkpoint_sink
        self._checkpoint_sink_accepts_frozen = checkpoint_sink_accepts_frozen
        self._agent_run_id = agent_run_id
        self._delegation_tool_names = delegation_tool_names
        self._mcp_request_tools: tuple[int, dict[str, str]] | None = None
        self._mcp_calls: dict[tuple[str, str], str] = {}
        self._preview_tools: tuple[int, dict[str, str]] | None = None
        initial_request = initial_messages[-1] if initial_messages else None
        self._initial_request = (
            freeze_model_messages((initial_request,))[0]
            if isinstance(initial_request, ModelRequest)
            and initial_request.run_id and initial_request.run_id != agent_run_id
            else None
        )
        self._run: AgentRunRecord | None = None
        self._next_event_index = 0
        self._tool_events: dict[str, set[str]] = {}
        self._tool_operation_ids: dict[str, str] = {}
        self._tool_execution_metadata: dict[str, tuple[dict[str, str], str | None]] = {}
        self._tool_results: dict[str, ToolReturnPart] = {}
        self._tool_timings: dict[str, dict[str, JsonValue]] = {}
        self._restored_tool_results: set[str] = set()
        self._restored_tool_calls: dict[str, ToolCallPart] = {}
        self._restored_pending = False
        self._tool_call_origins: dict[str, tuple[int, int, int]] = {}
        self._model_responses: dict[int, tuple[int, tuple[int, ...]]] = {}
        self.context_projection = RunContextProjection(
            agent_run_id, initial_messages if capture_interactions else (),
            initial_context if capture_interactions else None,
        )
        self.model_interactions = (ModelInteractionCapture(
            cast(TraceStagingPort, store), agent_run_id, self.context_projection, initial_attachments,
        ) if capture_interactions else None)
        self._message_archive = MessageArchive()
        self._transcript_messages = self._message_archive.snapshot(())
        self._pending_parts: dict[str, ModelMessage] = {}
        self._stream_position: dict[str, JsonValue] = {}
        self._streaming = False
        self._thinking_started: dict[int, tuple[str, int]] = {}
        self._thinking_elapsed: dict[int, tuple[ThinkingPart, dict[str, JsonValue]]] = {}
        self._last_response_position: tuple[int, int] | None = None

    @property
    def stream_position(self) -> Mapping[str, JsonValue]:
        return {
            key: self._stream_position[key]
            for key in ("model_request_seq", "stream_attempt_seq", "message_seq")
            if key in self._stream_position
        }

    def observe_stream_attempt(self, fact: ModelRequestFact, attempt: ModelStreamAttempt) -> None:
        if attempt.status == "RUNNING":
            self._thinking_started.clear()
            self._stream_position = {
                "model_request_seq": fact.model_request_seq,
                "stream_attempt_seq": attempt.stream_attempt_seq,
            }
        elif attempt.status in {"FAILED", "CANCELLED"}:
            self._thinking_started.clear()
            self._thinking_elapsed.clear()
            # These previews belong to the failed attempt, not the next canonical message.
            self._pending_parts = {
                key: value for key, value in self._pending_parts.items()
                if not isinstance(value, ModelResponse)
            }

    def direct_stream_attempt_seq(self, model_request_seq: int) -> int | None:
        """Use a request-local first attempt for genuine streams without transport tracking."""
        return 1 if (self._streaming
                     and self._stream_position.get("model_request_seq") == model_request_seq
                     and "stream_attempt_seq" not in self._stream_position) else None

    def observe_thinking_part(self, part: ThinkingPart, index: int, *, complete: bool) -> dict[str, JsonValue] | None:
        if not self._streaming or "message_seq" in self._stream_position:
            return None
        if not complete:
            self._thinking_started[index] = (datetime.now(timezone.utc).isoformat(), monotonic_ns())
            return None
        started = self._thinking_started.pop(index, None)
        if started is None:
            return None
        timing = {"started_at": started[0], "duration_ms": (monotonic_ns() - started[1]) // 1_000_000}
        self._thinking_elapsed[index] = (part, timing)
        return timing

    def response_message_seq(self, model_request_seq: int) -> int | None:
        position = self._last_response_position
        return position[1] if position is not None and position[0] == model_request_seq else None

    @property
    def agent_run_id(self) -> str:
        return self._agent_run_id

    @property
    def execution_id(self) -> str | None:
        return self._execution_id

    @property
    def store(self) -> AgentRunStore:
        return self._store

    def stage_run_source(self, record: NativeRunRecord) -> None:
        """Pass admitted native metadata without treating it as a commit receipt."""
        if record.run_id != self._agent_run_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if isinstance(self._store, RuntimeAgentRunStore):
            self._store.stage_run_source(record)

    async def register_agent_run(self, record: AgentRunRecord) -> None:
        if record.agent_run_id != self._agent_run_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_run_replay", "reason": "agent_run_owner_mismatch"},
            )
        if self._run is not None and self._run != record:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._run = record
        await self._store.register_agent_run(record, execution_id=self._execution_id)
        # Native StepPersistence registers a fresh run for each attempt; a
        # previous snapshot under this identity cannot be a recovery source.
        previous = (None if isinstance(self._store, RuntimeAgentRunStore)
                    and self._store.execution_persistence(record.agent_run_id)[1]
                    else await self.latest_checkpoint(include_interrupted=True))
        if previous is not None:
            self._transcript_messages = self._message_archive.snapshot(previous.messages)
        observed = (
            self._store.staged_transcript(record.agent_run_id)
            if isinstance(self._store, (RuntimeAgentRunStore, StagingAgentRunStore))
            else None
        )
        if observed is not None:
            self._transcript_messages = self._message_archive.snapshot(observed.messages)
            if observed.pending is not None:
                self._restored_pending = True
                if len(observed.pending.parts) != len(observed.pending_keys):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "agent_run_replay", "reason": "pending_parts_and_keys_count_mismatch"},
                    )
                for key, part in zip(observed.pending_keys, observed.pending.parts):
                    if isinstance(part, ToolReturnPart):
                        started_at, duration_ms = message_part_timing(observed.pending, part.tool_call_id)
                        if duration_ms is not None:
                            self._tool_timings[part.tool_call_id] = {"started_at": started_at, "duration_ms": duration_ms}
                    self._pending_parts[key] = freeze_model_messages((
                        ModelResponse(parts=[part])
                        if isinstance(observed.pending, ModelResponse)
                        else ModelRequest(parts=[part]),
                    ))[0]
        self._restored_tool_results = {
            part.tool_call_id
            for message in self._transcript_messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_call_id
            and not self._is_interrupted_tool_placeholder(part)
        }
        for message in (*self._transcript_messages, *self._pending_parts.values()):
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id:
                    previous_call = self._restored_tool_calls.get(part.tool_call_id)
                    if previous_call is not None and not self._same_tool_call(previous_call, part):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "agent_run_replay", "reason": "conflicting_tool_call_duplicate"},
                        )
                    self._restored_tool_calls[part.tool_call_id] = part
                if (isinstance(part, ToolReturnPart) and part.tool_call_id
                        and not self._is_interrupted_tool_placeholder(part)):
                    previous_result = self._tool_results.get(part.tool_call_id)
                    if previous_result is not None and not self._same_tool_result(previous_result, part):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "agent_run_replay", "reason": "conflicting_tool_result_duplicate"},
                        )
                    self._tool_results[part.tool_call_id] = part
        events = await self._store.list_events(agent_run_id=record.agent_run_id)
        for event in events:
            message_seq = event.metadata.get(MESSAGE_SEQ_METADATA_KEY)
            if event.event_type == "MODEL_REQUEST_SUCCEEDED" and message_seq is not None:
                model_request_seq = event.metadata.get(MODEL_REQUEST_SEQ_METADATA_KEY)
                if (
                    not message_seq.isdigit()
                    or int(message_seq) < 1
                    or model_request_seq is None
                    or not model_request_seq.isdigit()
                    or int(model_request_seq) < 1
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "agent_run_replay", "reason": "model_request_or_message_sequence_invalid"},
                    )
                message_index = int(message_seq) - 1
                if message_index >= len(self._transcript_messages):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "agent_run_replay", "reason": "response_message_index_out_of_range"},
                    )
                response = self._transcript_messages[message_index]
                if not isinstance(response, ModelResponse):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "agent_run_replay", "reason": "saved_response_message_has_wrong_type"},
                    )
                replayed_indices: list[int] = []
                seen_call_ids: set[str] = set()
                for part_index, part in enumerate(response.parts):
                    if isinstance(part, ToolCallPart):
                        if part.tool_call_id in seen_call_ids:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "agent_run_replay", "reason": "duplicate_model_response_tool_call_id"},
                            )
                        seen_call_ids.add(part.tool_call_id)
                        if part.tool_call_id in self._tool_call_origins:
                            replayed_indices.append(part_index)
                        else:
                            self._tool_call_origins[part.tool_call_id] = (int(model_request_seq), int(message_seq), part_index)
                replayed = event.metadata.get(REPLAYED_TOOL_CALL_INDICES_METADATA_KEY)
                if replayed != (json.dumps(replayed_indices) if replayed_indices else None):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "agent_run_replay", "reason": "replayed_part_indices_mismatch"},
                    )
            if event.tool_call_id is not None and event.event_type.startswith(
                "TOOL_CALL_"
            ) and not (
                event.event_type == "TOOL_CALL_FAILED"
                and event.metadata.get(TOOL_ERROR_CODE_METADATA_KEY) == ErrorCode.TOOL_EFFECT_UNKNOWN.value
            ):
                self._tool_events.setdefault(event.tool_call_id, set()).add(
                    event.event_type
                )
        self._next_event_index = max((event.event_index for event in events), default=-1) + 1

    async def append_event(self, event: StepEvent) -> None:
        if event.agent_run_id != self._agent_run_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_run_event", "reason": "agent_run_owner_mismatch"},
            )
        await self._store.append_event(event, execution_id=self._execution_id)

    async def record_native_event(self, run: NativeRunRecord, source: NativeStepEvent) -> None:
        """Keep the original Trace position while staging the canonical native lifecycle."""
        if not isinstance(self._store, RuntimeAgentRunStore) or self._run is None:
            raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, safe_details={
                "phase": "native_agent_run_record", "reason": "canonical_run_store_or_run_missing",
            })
        event_index = self._next_event_index
        event = self._store.project_native_event(source, event_index=event_index)
        if (run.run_id != self._agent_run_id or source.run_id != run.run_id
                or event.agent_run_id != self._run.agent_run_id):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_run_event", "reason": "native_event_owner_mismatch"},
            )
        await self._store.stage_native_event(run, source, event)
        self._next_event_index += 1
        await self.append_event(event)

    async def record_event(
        self,
        event_type: StepEventType,
        step_index: int,
        *,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        error: str | None = None,
        metadata: Mapping[str, str] | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        run = self._run
        if run is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_run_event", "reason": "active_run_missing"},
            )
        if tool_call_id is not None and event_type.startswith("TOOL_CALL_") and not (
            event_type == "TOOL_CALL_FAILED" and metadata is not None
            and metadata.get(TOOL_ERROR_CODE_METADATA_KEY) == ErrorCode.TOOL_EFFECT_UNKNOWN.value
        ):
            self._tool_events.setdefault(tool_call_id, set()).add(event_type)
        if tool_call_id in self._tool_operation_ids:
            metadata = {**({} if metadata is None else metadata),
                        TOOL_OPERATION_ID_METADATA_KEY: self._tool_operation_ids[tool_call_id]}
        if (selector := self._mcp_calls.get((tool_call_id, tool_name))) is not None and event_type.startswith("TOOL_CALL_"):
            metadata = {**(metadata or {}), TOOL_MCP_SELECTOR_METADATA_KEY: selector}
        event_index = self._next_event_index
        self._next_event_index += 1
        await self.append_event(
            StepEvent(
                agent_run_id=run.agent_run_id,
                event_type=event_type,
                step_index=step_index,
                timestamp=(datetime.now(timezone.utc) if timestamp is None else timestamp),
                agent_conversation_id=run.agent_conversation_id,
                parent_agent_run_id=run.parent_agent_run_id,
                agent_id=run.agent_id,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                error=error,
                metadata={} if metadata is None else dict(metadata),
                idempotency_key=(
                    f"{event_index}:{step_index}:{event_type}:{tool_call_id or ''}"
                ),
                event_index=event_index,
            )
        )

    async def save_checkpoint(self, checkpoint: AgentRunCheckpoint) -> None:
        if checkpoint.agent_run_id != self._agent_run_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "agent_run_checkpoint", "reason": "checkpoint_run_owner_mismatch"},
            )
        accepts_frozen = (self._checkpoint_sink_accepts_frozen if self._checkpoint_sink is not None
                          else type(self._store) in (RuntimeAgentRunStore, StagingAgentRunStore))
        if not accepts_frozen:
            checkpoint = replace(checkpoint, messages=list(checkpoint.messages), context_messages=(
                None if checkpoint.context_messages is None else list(checkpoint.context_messages)))
        if self._checkpoint_sink is not None:
            await self._checkpoint_sink(checkpoint)
        else:
            await self._store.save_checkpoint(checkpoint, execution_id=self._execution_id)

    async def latest_checkpoint(
        self,
        *,
        include_interrupted: bool = False,
    ) -> AgentRunCheckpoint | None:
        return await self._store.latest_checkpoint(
            agent_run_id=self._agent_run_id,
            include_interrupted=include_interrupted,
        )

    def request_already_captured(self, messages: Sequence[ModelMessage]) -> bool:
        initial_request, self._initial_request = self._initial_request, None
        if self._pending_parts or not messages:
            return False
        request = freeze_model_messages((messages[-1],))[0]
        # Dispatch may restamp a source request without creating a new raw
        # occurrence; its source identity and full contents must still match.
        if initial_request is not None and replace(request, timestamp=initial_request.timestamp) == initial_request:
            return True
        if not self._transcript_messages:
            return False
        latest = self._transcript_messages[-1]
        return isinstance(latest, ModelRequest) and latest == request

    def _pending_matches(self, message: ModelMessage) -> bool:
        if isinstance(message, ModelResponse):
            parts = {f"part:{index}": part for index, part in enumerate(message.parts)}
        else:
            parts = {
                f"tool_result:{part.tool_call_id}": part
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            }
        return all(
            type(pending) is type(message)
            and key in parts and pending.parts[0] == parts[key]
            for key, pending in self._pending_parts.items()
        )

    @staticmethod
    def _attach_part_timings(
        message: ModelMessage, duration_key: str, start_key: str, measured: dict[str, dict[str, JsonValue]],
    ) -> None:
        if not measured:
            return
        metadata = dict(message.metadata or {})
        durations = metadata.get(duration_key)
        metadata[duration_key] = {
            **(durations if isinstance(durations, Mapping) else {}),
            **{key: timing["duration_ms"] for key, timing in measured.items()},
        }
        observed = {key: timing["started_at"] for key, timing in measured.items() if timing["started_at"] is not None}
        if observed:
            starts = metadata.get(start_key)
            metadata[start_key] = {**(starts if isinstance(starts, Mapping) else {}), **observed}
        # The SDK retains this message for both the native checkpoint and the transcript.
        message.metadata = metadata

    def _attach_tool_timings(self, request: ModelRequest) -> None:
        if not self._tool_timings:
            return
        timings = {
            part.tool_call_id: self._tool_timings[part.tool_call_id]
            for part in request.parts
            if (isinstance(part, ToolReturnPart) and part.tool_call_id in self._tool_timings
                and not self._is_interrupted_tool_placeholder(part))
        }
        self._attach_part_timings(request, TOOL_ELAPSED_MS_METADATA_KEY, TOOL_STARTED_AT_METADATA_KEY, timings)

    def append_transcript_message(self, message: ModelMessage) -> ModelMessage:
        if isinstance(message, ModelRequest):
            self._attach_tool_timings(message)
        frozen = freeze_model_messages((message,))[0]
        if isinstance(frozen, ModelRequest):
            parts = []
            for part in frozen.parts:
                if (isinstance(part, ToolReturnPart) and part.tool_call_id
                        and not self._is_interrupted_tool_placeholder(part)):
                    previous = self._tool_results.get(part.tool_call_id)
                    if previous is not None:
                        if not self._same_tool_result(previous, part):
                            raise AIError(ErrorCode.STORAGE_CONFLICT)
                        if part.tool_call_id in self._restored_tool_results:
                            continue
                        part = previous
                parts.append(part)
            if not parts and frozen.parts:
                return frozen
            frozen = replace(frozen, parts=parts)
        if self._pending_parts and not self._pending_matches(frozen) and (
            self._restored_pending or any(
                self._is_interrupted_tool_placeholder(part)
                for pending in self._pending_parts.values() for part in pending.parts
            )
        ):
            self.finish_transcript(interrupted=True)
        for part in frozen.parts:
            if (isinstance(part, ToolReturnPart) and part.tool_call_id
                    and not self._is_interrupted_tool_placeholder(part)):
                previous = self._tool_results.get(part.tool_call_id)
                if previous is not None and not self._same_tool_result(previous, part):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                self._tool_results[part.tool_call_id] = part
        local_index = len(self._transcript_messages)
        self._transcript_messages = self._message_archive.append(self._transcript_messages, (frozen,))
        if self.model_interactions is not None:
            self.context_projection.append_source(frozen, local_index)
        self._pending_parts.clear()
        self._restored_pending = False
        self._stage_transcript()
        return self._transcript_messages[-1]

    def stage_response_part(
        self, part: ModelResponsePart, part_index: int, *, complete: bool = True,
    ) -> int:
        if self._restored_pending and self._pending_parts and not isinstance(
            next(iter(self._pending_parts.values())), ModelResponse,
        ):
            self.finish_transcript(interrupted=True)
        sequence = self.response_message_seq(self._stream_position.get("model_request_seq"))
        if sequence is not None and complete:
            # Native synthesizes part events after a direct response is already
            # captured. They describe that occurrence, not another transcript.
            captured = self._transcript_messages[sequence - 1]
            if (not isinstance(captured, ModelResponse) or part_index < 0 or part_index >= len(captured.parts)
                    or captured.parts[part_index] != part):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "response_part_staging", "reason": "captured_response_part_mismatch"},
                )
            self._pending_parts.pop(f"part:{part_index}", None)
            return sequence
        if complete and isinstance(part, ToolCallPart) and part.tool_call_id in self._tool_call_origins:
            previous = self._restored_tool_calls.get(part.tool_call_id)
            if previous is None or not self._same_tool_call(previous, part):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        key = f"part:{part_index}"
        self._pending_parts[key] = freeze_model_messages(
            (ModelResponse(parts=[part]),)
        )[0]
        # A completed response part is still inside an unfinished request.
        # Keep it local until request completion or an interrupted terminal drain.
        return len(self._transcript_messages) + 1

    def stage_response_delta(self, delta: ModelResponsePartDelta, part_index: int) -> None:
        key = f"part:{part_index}"
        pending = self._pending_parts.get(key)
        if not isinstance(pending, ModelResponse) or len(pending.parts) != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "response_delta_staging", "reason": "pending_response_or_part_count_invalid"},
            )
        self._pending_parts[key] = replace(pending, parts=[delta.apply(pending.parts[0])])

    def stage_tool_result(self, part: ToolReturnPart) -> None:
        pending = self._pending_parts.get(f"tool_result:{part.tool_call_id}")
        if pending is not None:
            previous = pending.parts[0]
            if isinstance(previous, ToolReturnPart) and self._is_interrupted_tool_placeholder(previous):
                if self._same_tool_result(previous, part):
                    part = previous
                else:
                    self.finish_transcript(interrupted=True)
        # Each result is complete even while sibling calls are still running.
        key = f"tool_result:{part.tool_call_id}"
        self._pending_parts[key] = freeze_model_messages(
            (ModelRequest(parts=[part]),)
        )[0]
        self._stage_transcript()

    async def commit_history_boundary(self) -> None:
        if self._history_boundary is not None:
            await self._history_boundary()

    def remember_tool_operation(self, tool_call_id: str, operation_id: str) -> None:
        """Retain the admitted identity for later immutable tool event facts."""
        prior = self._tool_operation_ids.get(tool_call_id)
        if prior is not None and prior != operation_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_operation_identity", "reason": "tool_call_bound_to_conflicting_operation"},
            )
        self._tool_operation_ids[tool_call_id] = operation_id

    def delegate_receipt_metadata(self, part: ToolReturnPart) -> dict[str, str]:
        summary = delegate_result_summary(part, tool_names=self._delegation_tool_names)
        return {} if summary is None else {
            DELEGATE_RESULT_METADATA_KEY: canonical_json_bytes(summary).decode("utf-8"),
        }

    def remember_tool_execution(
        self,
        tool_call_id: str,
        *,
        metadata: Mapping[str, str],
        error: str | None = None,
    ) -> None:
        self._tool_execution_metadata[tool_call_id] = (dict(metadata), error)

    async def record_tool_start(
        self, part: ToolCallPart | ToolReturnPart, step_index: int, *,
        source_messages: Sequence[ModelMessage] = (),
    ) -> None:
        self.mcp_selector_for_call(part, source_messages)
        if "TOOL_CALL_STARTED" in self._tool_events.get(part.tool_call_id, ()):
            return
        model_request_seq = self.model_request_seq_for_tool_call(part.tool_call_id)
        metadata = (
            {}
            if model_request_seq is None
            else {MODEL_REQUEST_SEQ_METADATA_KEY: str(model_request_seq)}
        )
        if part.tool_name in self._delegation_tool_names:
            metadata[DELEGATE_CALL_METADATA_KEY] = "true"
        await self.record_event(
            "TOOL_CALL_STARTED",
            step_index,
            tool_call_id=part.tool_call_id,
            tool_name=part.tool_name,
            metadata=metadata,
        )
        await self.commit_history_boundary()

    async def record_tool_result_boundary(
        self, part: ToolReturnPart, step_index: int, *, duration_ms: int | None = None,
        started_at: str | None = None,
    ) -> int | None:
        if self._is_interrupted_tool_placeholder(part):
            duration_ms = None
        elif duration_ms is not None:
            timing = self._tool_timings.setdefault(part.tool_call_id, {"started_at": started_at, "duration_ms": duration_ms})
            duration_ms = cast(int, timing["duration_ms"])
        interrupted = await await_request_handoff(
            self._record_tool_result_boundary(part, step_index)
        )
        if interrupted:
            raise asyncio.CancelledError
        return duration_ms

    def _same_tool_call(self, previous: ToolCallPart, current: ToolCallPart) -> bool:
        return previous.tool_name == current.tool_name and previous.args_as_dict() == current.args_as_dict()

    def _same_tool_result(
        self,
        previous: ToolReturnPart,
        current: ToolReturnPart,
    ) -> bool:
        return type(previous) is type(current) and previous == replace(
            current, timestamp=previous.timestamp,
        )

    def _is_interrupted_tool_placeholder(self, part: object) -> bool:
        return (
            isinstance(part, ToolReturnPart)
            and part.outcome == "interrupted"
            and isinstance(part.metadata, Mapping)
            and part.metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY) is True
        )

    async def _record_tool_result_boundary(
        self, part: ToolReturnPart, step_index: int
    ) -> None:
        if self._is_interrupted_tool_placeholder(part):
            self.stage_tool_result(part)
            await self.commit_history_boundary()
            return
        previous = self._tool_results.get(part.tool_call_id)
        recorded = self._tool_events.get(part.tool_call_id, set())
        if previous is not None:
            if not self._same_tool_result(previous, part):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if recorded.intersection({"TOOL_CALL_SUCCEEDED", "TOOL_CALL_FAILED"}):
                return
        else:
            self.stage_tool_result(part)
        model_request_seq = self.model_request_seq_for_tool_call(part.tool_call_id)
        metadata = (
            {}
            if model_request_seq is None
            else {MODEL_REQUEST_SEQ_METADATA_KEY: str(model_request_seq)}
        )
        execution_metadata, execution_error = self._tool_execution_metadata.pop(
            part.tool_call_id, ({}, None)
        )
        metadata.update(execution_metadata)
        if (delivery := tool_delivery_summary(part)) is not None:
            metadata[TOOL_DELIVERY_METADATA_KEY] = delivery
        metadata.update(self.delegate_receipt_metadata(part))
        await self.record_tool_start(part, step_index)
        if not recorded.intersection({"TOOL_CALL_SUCCEEDED", "TOOL_CALL_FAILED"}):
            succeeded = isinstance(part, ToolReturnPart) and part.outcome == "success"
            await self.record_event(
                "TOOL_CALL_SUCCEEDED" if succeeded else "TOOL_CALL_FAILED",
                step_index,
                tool_call_id=part.tool_call_id,
                tool_name=part.tool_name,
                metadata=metadata,
                error=execution_error if not succeeded else None,
            )
        await self.commit_history_boundary()
        if previous is None:
            self._tool_results[part.tool_call_id] = freeze_model_messages((
                ModelRequest(parts=[part]),
            ))[0].parts[0]

    def _stage_transcript(self) -> None:
        pending = None
        keys = tuple(self._pending_parts)
        if keys:
            first = self._pending_parts[keys[0]]
            parts = [part for key in keys for part in self._pending_parts[key].parts]
            pending = (
                ModelResponse(parts=parts)
                if isinstance(first, ModelResponse)
                else ModelRequest(parts=parts)
            )
            if isinstance(pending, ModelRequest):
                self._attach_tool_timings(pending)
        self._staging_store.stage_transcript(
            self._agent_run_id,
            StagedTranscript(self._transcript_messages, pending, keys),
        )

    def finish_transcript(self, *, interrupted: bool = False) -> None:
        """Retain confirmed parts when no next request can capture their message."""
        if (self.response_message_seq(self._stream_position.get("model_request_seq")) is not None and self._pending_parts
                and all(isinstance(value, ModelResponse) for value in self._pending_parts.values())):
            # Cancellation may interrupt synthetic events for an already captured
            # result. The canonical response remains the sole stored occurrence.
            self._pending_parts.clear()
            self._stage_transcript()
            return
        if self._pending_parts:
            first = next(iter(self._pending_parts.values()))
            parts = [
                part
                for message in self._pending_parts.values()
                for part in message.parts
            ]
            message = (
                ModelResponse(parts=parts)
                if isinstance(first, ModelResponse)
                else ModelRequest(parts=parts)
            )
            if interrupted:
                message.state = "interrupted"
            restored = self._restored_pending
            self.append_transcript_message(message)
            if restored:
                self._restored_tool_results.update(
                    part.tool_call_id for part in parts
                    if isinstance(part, ToolReturnPart) and part.tool_call_id
                    and not self._is_interrupted_tool_placeholder(part)
                )

    def release_transcript(self) -> None:
        """Drop the recorder's detached view after ephemeral run settlement."""
        self._transcript_messages = self._message_archive.snapshot(())
        self._pending_parts.clear()
        self.context_projection.release_source_index()

    def transcript_messages(self) -> MessageSnapshot:
        """Expose owned immutable history; SDK values read from it are detached."""
        return self._transcript_messages

    def remember_context_projection(
        self,
        source: Sequence[ModelMessage],
        projected: Sequence[ModelMessage] | None,
    ) -> None:
        self.context_projection.remember_context_projection(source, projected)

    @property
    def projected_context_messages(self) -> tuple[ModelMessage, ...]:
        return self.context_projection.projected_messages

    def checkpoint_context(
        self,
        messages: Sequence[ModelMessage],
        *,
        pending: ModelMessage | None = None,
    ) -> tuple[list[ModelMessage], int | None]:
        return self.context_projection.checkpoint_context(messages, pending=pending, execution_id=self._execution_id)

    def begin_model_interaction(
        self,
        fact: ModelRequestFact,
        model: Model,
        messages: Sequence[ModelMessage],
        model_settings: ModelSettings | None,
        parameters: ModelRequestParameters,
        streaming: bool,
        model_id: str | None = None,
        source_messages: Sequence[ModelMessage] | None = None,
    ) -> None:
        self._stream_position = {"model_request_seq": fact.model_request_seq}
        self._streaming = streaming
        self._thinking_started.clear()
        self._thinking_elapsed.clear()
        if self.model_interactions is not None:
            self.model_interactions.begin_model_interaction(
                fact, model, messages, model_settings, parameters, streaming, model_id, source_messages,
            )

    def prepare_model_interaction(
        self,
        fact: ModelRequestFact,
        model: Model,
        messages: Sequence[ModelMessage],
        model_settings: ModelSettings | None,
        parameters: ModelRequestParameters,
        streaming: bool,
        model_id: str | None = None,
        source_messages: Sequence[ModelMessage] | None = None,
    ) -> None:
        self._streaming = streaming
        if fact.purpose == "agent":
            request = messages[-1] if messages else None
            source_request = source_messages[-1] if source_messages else None
            # Freeze one canonical tool-result message for Trace and checkpoint.
            if isinstance(request, ModelRequest):
                self._attach_tool_timings(request)
            if source_request is not request and isinstance(source_request, ModelRequest):
                self._attach_tool_timings(source_request)
            self._mcp_request_tools = (fact.model_request_seq, {
                tool.name: selector for tool in parameters.function_tools
                if (tool.metadata or {}).get(TOOL_CLASS_METADATA_KEY) == "mcp"
                and isinstance(selector := (tool.metadata or {}).get(TOOL_MCP_SELECTOR_METADATA_KEY), str)
                and mcp_model_tool_identity(tool.name, selector) is not None
            })
            self._preview_tools = (fact.model_request_seq, {
                tool.name: field for tool in parameters.function_tools
                if (field := tool_argument_preview_field(tool.metadata)) is not None
            })
        if self.model_interactions is not None:
            self.model_interactions.prepare_model_interaction(
                fact, model, messages, model_settings, parameters, streaming, model_id, source_messages,
            )

    def finish_model_interaction(
        self,
        fact: ModelRequestFact,
        *,
        model: Model,
        response: ModelResponse | None,
        status: str,
        error_code: str | None,
        duration_ns: int,
        usage: RequestUsage | RunUsage | None,
        client_requests: tuple[ModelClientRequest, ...] | None = None,
        stream_attempts: tuple[ModelStreamAttempt, ...] | None = None,
    ) -> None:
        response_message_index = None
        response_error = None
        if status == "SUCCEEDED" and fact.purpose == "agent" and response is not None:
            try:
                response_message_index, _ = self._capture_model_response(fact, response)
                response = cast(ModelResponse, self._transcript_messages[response_message_index])
            except AIError as error:
                # Invalid tool calls remain inspectable without entering the transcript.
                response_error = error
        if status in {"FAILED", "CANCELLED"} and stream_attempts is not None:
            # A failed continuation may still contain earlier completed segments.
            # Keep the SDK aggregate as interrupted trace, never as agent history.
            response = (replace(response, state="interrupted") if response is not None
                        and any(attempt.status == "SUCCEEDED" for attempt in stream_attempts) else None)
        if status in {"FAILED", "CANCELLED"} and fact.purpose == "agent" and stream_attempts is None:
            if response is None and self._pending_parts:
                first = next(iter(self._pending_parts.values()))
                if isinstance(first, ModelResponse):
                    response = replace(first, parts=[
                        part for message in self._pending_parts.values() for part in message.parts
                    ])
            if response is not None:
                response = replace(response, state="interrupted")
                response = cast(ModelResponse, self.append_transcript_message(response))
                response_message_index = len(self._transcript_messages) - 1
        if self.model_interactions is not None:
            self.model_interactions.finish_model_interaction(
                fact, model=model, response=response, status=status, error_code=error_code,
                duration_ns=duration_ns, usage=usage, client_requests=client_requests,
                response_message_index=response_message_index, stream_attempts=stream_attempts,
            )
        if response_error is not None:
            raise response_error
        if response_message_index is not None:
            self._stream_position["message_seq"] = response_message_index + 1

    def _capture_model_response(
        self, fact: ModelRequestFact, response: ModelResponse,
    ) -> tuple[int, tuple[int, ...]]:
        captured = self._model_responses.get(fact.model_request_seq)
        if captured is not None:
            return captured
        replayed_indices: list[int] = []
        new_calls: dict[str, int] = {}
        previews: dict[str, str] = {}
        seen_call_ids: set[str] = set()
        for part_index, part in enumerate(response.parts):
            if not isinstance(part, ToolCallPart):
                continue
            call_id = part.tool_call_id
            if not isinstance(call_id, str) or not call_id or call_id in seen_call_ids:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "response_capture", "reason": "tool_call_id_invalid_or_duplicate"},
                )
            seen_call_ids.add(call_id)
            if (preview := self._preview_tool_arguments(fact, part)) is not None:
                previews[call_id] = preview
            if call_id in self._tool_call_origins:
                previous_call = self._restored_tool_calls.get(call_id)
                if previous_call is None or not self._same_tool_call(previous_call, part):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                replayed_indices.append(part_index)
            else:
                new_calls[call_id] = part_index
        elapsed = {
            str(index): measurement[1]
            for index, part in enumerate(response.parts)
            if (measurement := self._thinking_elapsed.get(index)) is not None and measurement[0] == part
        }
        self._attach_part_timings(response, THINKING_ELAPSED_MS_METADATA_KEY, THINKING_STARTED_AT_METADATA_KEY, elapsed)
        if previews or TOOL_ARGUMENT_PREVIEWS_METADATA_KEY in (response.metadata or {}):
            metadata = dict(response.metadata or {})
            if previews:
                metadata[TOOL_ARGUMENT_PREVIEWS_METADATA_KEY] = previews
            else:
                metadata.pop(TOOL_ARGUMENT_PREVIEWS_METADATA_KEY)
            response.metadata = metadata or None
        if self._mcp_request_tools is not None and self._mcp_request_tools[0] == fact.model_request_seq:
            mcp_tools = self._mcp_request_tools[1]
        else:
            mcp_tools = {}
        calls = {}
        if mcp_tools:
            for part in response.parts:
                if isinstance(part, ToolCallPart) and (selector := mcp_tools.get(part.tool_name)) is not None:
                    calls[part.tool_call_id] = selector
                    self._mcp_calls[part.tool_call_id, part.tool_name] = selector
        if calls or MCP_CALL_SELECTORS_METADATA_KEY in (response.metadata or {}):
            metadata = dict(response.metadata or {})
            if calls:
                metadata[MCP_CALL_SELECTORS_METADATA_KEY] = calls
            else:
                metadata.pop(MCP_CALL_SELECTORS_METADATA_KEY)
            response.metadata = metadata or None
        self.append_transcript_message(response)
        message_seq = len(self._transcript_messages)
        for call_id, part_index in new_calls.items():
            self._tool_call_origins[call_id] = (fact.model_request_seq, message_seq, part_index)
        captured = (message_seq - 1, tuple(replayed_indices))
        self._model_responses[fact.model_request_seq] = captured
        self._last_response_position = (fact.model_request_seq, message_seq)
        return captured

    def mcp_selector_for_call(
        self, part: ToolCallPart | ToolReturnPart, source_messages: Sequence[ModelMessage] = (),
    ) -> str | None:
        key = (part.tool_call_id, part.tool_name)
        if (selector := self._mcp_calls.get(key)) is not None:
            return selector
        if not part.tool_name.startswith("mcp__"):
            return None
        for message in reversed(source_messages):
            if not isinstance(message, ModelResponse):
                continue
            if not any(isinstance(call, ToolCallPart) and (call.tool_call_id, call.tool_name) == key
                       for call in message.parts):
                continue
            claims = (message.metadata or {}).get(MCP_CALL_SELECTORS_METADATA_KEY)
            recovered = claims.get(part.tool_call_id) if isinstance(claims, Mapping) else None
            if isinstance(recovered, str) and mcp_model_tool_identity(part.tool_name, recovered) is not None:
                self._mcp_calls[key] = recovered
                return recovered
            return None
        return None

    def tool_argument_preview_for_call(self, tool_call_id: str) -> str | None:
        position = self._tool_call_origins.get(tool_call_id)
        if position is None:
            return None
        message = self._transcript_messages[position[1] - 1]
        previews = (message.metadata or {}).get(TOOL_ARGUMENT_PREVIEWS_METADATA_KEY)
        return previews.get(tool_call_id) if isinstance(previews, Mapping) else None

    def _preview_tool_arguments(self, fact: ModelRequestFact, part: ToolCallPart) -> str | None:
        registered = self._preview_tools
        if registered is None or registered[0] != fact.model_request_seq:
            return None
        field = registered[1].get(part.tool_name)
        if field is None:
            return None
        try:
            value = part.args_as_dict().get(field)
        except (TypeError, ValueError):
            return None
        if field != "command":
            return tool_argument_preview(value)
        if not isinstance(value, str):
            return None
        command = "".join(char if char.isprintable() else " " for char in value)
        if not command.strip():
            return None
        return command if len(command) <= 80 else command[:79] + "…"

    def model_request_seq_for_tool_call(self, tool_call_id: str) -> int | None:
        origin = self._tool_call_origins.get(tool_call_id)
        return None if origin is None else origin[0]

    def tool_call_position(self, tool_call_id: str) -> tuple[int, int] | None:
        origin = self._tool_call_origins.get(tool_call_id)
        return None if origin is None else (origin[1], origin[2])

    async def record_model_event(
        self,
        fact: ModelRequestFact,
        *,
        phase: str,
        response: ModelResponse | None = None,
        error_code: str | None = None,
        usage: RequestUsage | RunUsage | None = None,
        include_observation: bool,
    ) -> None:
        run = self._run
        if run is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_event", "reason": "active_run_missing"},
            )
        event_types = {
            "started": "MODEL_REQUEST_STARTED",
            "completed": "MODEL_REQUEST_SUCCEEDED",
            "failed": "MODEL_REQUEST_FAILED",
            "cancelled": "MODEL_REQUEST_CANCELLED",
        }
        event_type = event_types.get(phase)
        if event_type is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_event", "reason": "unmapped_model_event_type"},
            )
        captured_response = None
        if fact.purpose == "agent" and phase == "completed" and response is not None:
            captured_response = self._capture_model_response(fact, response)
            response = cast(ModelResponse, self._transcript_messages[captured_response[0]])
        metadata = fact.metadata(
            include_observation=include_observation and fact.duration_ns is not None
        )
        if captured_response is not None:
            message_index, replayed_indices = captured_response
            if replayed_indices:
                metadata[REPLAYED_TOOL_CALL_INDICES_METADATA_KEY] = json.dumps(replayed_indices)
            metadata[MESSAGE_SEQ_METADATA_KEY] = str(message_index + 1)
        if not include_observation:
            metadata.pop(DURATION_NS_METADATA_KEY, None)
        if usage is None and response is not None:
            usage = model_response_usage(response)
        if usage is not None:
            metadata.update(
                {
                    MODEL_USAGE_INPUT_METADATA_KEY: str(usage.input_tokens),
                    MODEL_USAGE_OUTPUT_METADATA_KEY: str(usage.output_tokens),
                    MODEL_USAGE_CACHE_READ_METADATA_KEY: str(usage.cache_read_tokens),
                    MODEL_USAGE_CACHE_WRITE_METADATA_KEY: str(usage.cache_write_tokens),
                }
            )
        if phase == "started":
            timestamp = fact.started_at
        elif fact.finished_at is not None:
            timestamp = fact.finished_at
        else:
            timestamp = None
        await self.record_event(
            cast(StepEventType, event_type),
            fact.step_index,
            error=error_code,
            metadata=metadata,
            timestamp=timestamp,
        )
        await self.commit_history_boundary()
        self._model_responses.pop(fact.model_request_seq, None)



__all__ = ["AgentRunRecorder"]
