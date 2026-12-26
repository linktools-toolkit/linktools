#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process-local agent run staging and in-memory step archive."""

import asyncio
import hashlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pydantic_ai.messages import ModelMessage
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload
from ..model.messages import decode_model_messages, encode_model_messages
from ._transcript_staging import MessageArchive, StagedTranscript
from ._model_interaction import (
    ResolvedModelInteraction,
    StagedModelInteraction,
    pair_relocated_interactions,
)
from ._archive import PreparedArchive
from .contracts import (
    ContextProjection,
    InlineContextBlock,
    LoadedContextMessage,
    LoadedModelContext,
    ModelInteractionRecord,
    RuntimePayloadRef,
    TranscriptMessageRef,
    TranscriptSpanRef,
)
from ._model_client import prepare_client_requests, resolve_client_requests
from ._plan import PersistenceDomain
from ._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
    StepEvent,
    AgentRunStore,
)
from ._step_projection_contracts import ExecutionProjectionBatch, _ProjectionOffset, _validate_interaction_page


@dataclass(frozen=True, slots=True)
class _StagedCheckpoint:
    value: AgentRunCheckpoint

    @classmethod
    def freeze(cls, value: AgentRunCheckpoint, archive: MessageArchive) -> "_StagedCheckpoint":
        return cls(replace(
            value, messages=archive.snapshot(value.messages),
            context_messages=None if value.context_messages is None else archive.snapshot(value.context_messages),
        ))

    def materialize(self) -> AgentRunCheckpoint:
        return replace(
            self.value, messages=list(self.value.messages),
            context_messages=None if self.value.context_messages is None else list(self.value.context_messages),
        )

class _CheckpointSnapshot(Sequence[AgentRunCheckpoint]):
    def __init__(self, values: tuple[_StagedCheckpoint, ...]) -> None:
        self._values = values

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int | slice) -> "AgentRunCheckpoint | _CheckpointSnapshot":
        if isinstance(index, slice):
            return _CheckpointSnapshot(self._values[index])
        # Internal publication retains frozen contents; public reads materialize SDK lists.
        return replace(self._values[index].value)

class StagingAgentRunStore(AgentRunStore):
    """Process-local facts collected before owner materialization."""

    trace_discarded: bool = False

    def __init__(self) -> None:
        self._runs: dict[str, AgentRunRecord] = {}
        self._native_run_ids: set[str] = set()
        self._events: dict[str, list[StepEvent]] = {}
        self._checkpoints: dict[str, list[_StagedCheckpoint]] = {}
        self._checkpoint_bases: dict[str, int] = {}
        self._latest_checkpoints: dict[str, _StagedCheckpoint] = {}
        self._message_archives: dict[str, MessageArchive] = {}
        self._interactions: dict[str, list[StagedModelInteraction]] = {}
        self._interaction_dirty: dict[str, set[int]] = {}
        self._prepared_interactions: set[tuple[str, int]] = set()
        self._payloads: dict[str, dict[str, bytes]] = {}
        self._transcripts: dict[str, StagedTranscript] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    async def initialize(self) -> None:
        self._closed = False

    async def close(self) -> None:
        self._closed = True

    async def register_agent_run(
        self,
        record: AgentRunRecord,
        *,
        execution_id: str | None = None,
    ) -> None:
        del execution_id
        self._ensure_open()
        async with self._lock:
            self.register_agent_run_local(record)

    async def get_agent_run(self, *, agent_run_id: str) -> AgentRunRecord | None:
        self._ensure_open()
        return self.get_agent_run_local(agent_run_id)

    async def list_agent_runs(
        self, *, parent_agent_run_id: str | None = None, agent_conversation_id: str | None = None
    ) -> list[AgentRunRecord]:
        self._ensure_open()
        values = [
            value
            for value in self._runs.values()
            if (parent_agent_run_id is None or value.parent_agent_run_id == parent_agent_run_id)
            and (agent_conversation_id is None or value.agent_conversation_id == agent_conversation_id)
        ]
        return sorted(values, key=lambda value: (value.started_at, value.agent_run_id))

    async def append_event(
        self,
        event: StepEvent,
        *,
        execution_id: str | None = None,
    ) -> None:
        del execution_id
        self._ensure_open()
        async with self._lock:
            self.append_event_local(event)

    async def list_events(self, *, agent_run_id: str) -> list[StepEvent]:
        self._ensure_open()
        return self.list_events_local(agent_run_id)

    async def list_checkpoints(self, *, agent_run_id: str) -> list[AgentRunCheckpoint]:
        self._ensure_open()
        return self.list_checkpoints_local(agent_run_id)

    async def save_checkpoint(
        self,
        checkpoint: AgentRunCheckpoint,
        *,
        execution_id: str | None = None,
    ) -> None:
        del execution_id
        self._ensure_open()
        async with self._lock:
            self.save_checkpoint_local(checkpoint)

    async def latest_checkpoint(
        self,
        *,
        agent_run_id: str,
        include_interrupted: bool = False,
    ) -> AgentRunCheckpoint | None:
        self._ensure_open()
        return self.latest_checkpoint_local(
            agent_run_id,
            include_interrupted=include_interrupted,
        )

    def stage_transcript(self, agent_run_id: str, transcript: StagedTranscript) -> None:
        self._ensure_open()
        archive = self._message_archives.setdefault(agent_run_id, MessageArchive())
        self._transcripts[agent_run_id] = StagedTranscript(
            archive.snapshot(transcript.messages), transcript.pending, transcript.pending_keys,
        )

    def staged_transcript(self, agent_run_id: str) -> StagedTranscript | None:
        self._ensure_open()
        transcript = self._transcripts.get(agent_run_id)
        if transcript is not None:
            return transcript
        checkpoint = self._latest_checkpoints.get(agent_run_id)
        return None if checkpoint is None else StagedTranscript(checkpoint.value.messages)

    def intern_payload(self, agent_run_id: str, payload: bytes) -> tuple[str, int]:
        self._ensure_open()
        digest = hashlib.sha256(payload).hexdigest()
        self._payloads.setdefault(agent_run_id, {}).setdefault(digest, bytes(payload))
        return digest, len(payload)

    def staged_payload(self, agent_run_id: str, digest: str) -> bytes:
        self._ensure_open()
        try:
            return self._payloads[agent_run_id][digest]
        except KeyError as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "staged_payload_missing"},
            ) from error

    def stage_model_interaction(self, interaction: object) -> None:
        self._ensure_open()
        if not isinstance(interaction, StagedModelInteraction):
            raise TypeError("staged model interaction is invalid")
        values = self._interactions.setdefault(interaction.agent_run_id, [])
        if not values or interaction.model_request_seq == values[-1].model_request_seq + 1:
            values.append(interaction)
            self._interaction_dirty.setdefault(interaction.agent_run_id, set()).add(interaction.model_request_seq)
            return
        index = interaction.model_request_seq - values[0].model_request_seq
        if (
            index < 0
            or index >= len(values)
            or values[index].model_request_seq != interaction.model_request_seq
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "staged_interaction_sequence_missing"},
            )
        previous = values[index]
        if previous == interaction:
            return
        stable_previous = (
            previous.agent_run_id,
            previous.step_index,
            previous.model_request_seq,
            previous.purpose,
            previous.output_retry_index,
            previous.model,
            previous.request_context,
            previous.request_envelope_digest,
            previous.attachments,
            previous.started_at,
        )
        stable_current = (
            interaction.agent_run_id,
            interaction.step_index,
            interaction.model_request_seq,
            interaction.purpose,
            interaction.output_retry_index,
            interaction.model,
            interaction.request_context,
            interaction.request_envelope_digest,
            interaction.attachments,
            interaction.started_at,
        )
        if (
            previous.status != "RUNNING"
            or interaction.status == "RUNNING"
            or stable_previous != stable_current
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "staged_interaction_transition_mismatch"},
            )
        values[index] = interaction
        self._interaction_dirty.setdefault(interaction.agent_run_id, set()).add(interaction.model_request_seq)

    def prepare_model_interaction(self, interaction: object) -> None:
        """Freeze a pending request's prepared SDK input exactly once."""
        self._ensure_open()
        if not isinstance(interaction, StagedModelInteraction):
            raise TypeError("staged model interaction is invalid")
        values = self._interactions.get(interaction.agent_run_id, ())
        key = (interaction.agent_run_id, interaction.model_request_seq)
        if (not values or key in self._prepared_interactions
                or interaction.request_context is None or interaction.request_envelope_digest is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "interaction_preparation_context_missing"},
            )
        index = interaction.model_request_seq - values[0].model_request_seq
        if index < 0 or index >= len(values):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "prepared_interaction_index_outside_projection"},
            )
        previous = values[index]
        expected = replace(
            previous,
            model=interaction.model,
            request_context=interaction.request_context,
            request_envelope_digest=interaction.request_envelope_digest,
            attachments=interaction.attachments,
        )
        if previous.status != "RUNNING" or expected != interaction:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "prepared_interaction_transition_mismatch"},
            )
        values[index] = interaction
        self._interaction_dirty.setdefault(interaction.agent_run_id, set()).add(interaction.model_request_seq)
        self._prepared_interactions.add(key)

    def capture_interactions_local(self, agent_run_id: str) -> tuple[StagedModelInteraction, ...]:
        self._ensure_open()
        return tuple(self._interactions.get(agent_run_id, ()))

    def acknowledge_interactions_local(
        self, agent_run_id: str, interactions: Sequence[StagedModelInteraction],
    ) -> None:
        values = self._interactions.get(agent_run_id, ())
        dirty = self._interaction_dirty.get(agent_run_id)
        if not values or dirty is None:
            return
        first = values[0].model_request_seq
        for interaction in interactions:
            index = interaction.model_request_seq - first
            if 0 <= index < len(values) and values[index] == interaction:
                dirty.discard(interaction.model_request_seq)

    async def list_model_interactions(
        self,
        *,
        agent_run_id: str,
        after_model_request_seq: int | None = None,
        limit: int | None = None,
    ) -> list[object]:
        self._ensure_open()
        _validate_interaction_page(after_model_request_seq, limit)
        values = self._interactions.get(agent_run_id, ())
        if not values:
            return []
        start = (
            0
            if after_model_request_seq is None
            else max(
                0,
                after_model_request_seq - values[0].model_request_seq + 1,
            )
        )
        end = None if limit is None else start + limit
        return list(values[start:end])

    async def model_interaction_count(self, *, agent_run_id: str) -> int:
        self._ensure_open()
        values = self._interactions.get(agent_run_id, ())
        return values[-1].model_request_seq if values else 0

    async def resolve_model_interaction(
        self, interaction: object, *, include_client_requests: bool = False, include_content: bool = True,
    ) -> object:
        del interaction
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "step_archive", "reason": "model_interaction_requires_state_archive"},
        )

    async def resolve_model_interactions(
        self,
        interactions: Sequence[object],
        *,
        include_client_requests: bool = False,
        include_content: bool = True,
    ) -> list[object]:
        del interactions
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "step_archive", "reason": "model_interactions_require_state_archive"},
        )

    async def load_loaded_model_context(
        self,
        *,
        owner_id: str,
    ) -> LoadedModelContext:
        self._ensure_open()
        frozen = self._latest_checkpoints.get(owner_id)
        if frozen is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        checkpoint = frozen.value
        messages = checkpoint.messages if checkpoint.context_messages is None else checkpoint.context_messages
        return LoadedModelContext(
            tuple(LoadedContextMessage(message, None) for message in messages)
        )

    async def release_agent_run(
        self,
        agent_run_id: str,
        *,
        execution_id: str | None = None,
    ) -> None:
        del execution_id
        self.release_agent_run_local(agent_run_id)

    def register_agent_run_local(self, record: AgentRunRecord) -> None:
        self._ensure_open()
        previous = self._runs.get(record.agent_run_id)
        if previous is not None and previous != record:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._runs[record.agent_run_id] = record

    def adopt_native_run_local(self, record: AgentRunRecord) -> None:
        """Replace a staged candidate with its acknowledged native registration."""
        self._ensure_open()
        previous = self._runs.get(record.agent_run_id)
        if previous is None:
            return
        if (previous.agent_conversation_id, previous.parent_agent_run_id, previous.agent_id) != (
                record.agent_conversation_id, record.parent_agent_run_id, record.agent_id):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "adopted_run_identity_mismatch"},
            )
        self._runs[record.agent_run_id] = record
        self._native_run_ids.add(record.agent_run_id)

    def native_run_local(self, agent_run_id: str) -> AgentRunRecord | None:
        """Read an acknowledged registration retained until this staging run drains."""
        self._ensure_open()
        return self._runs.get(agent_run_id) if agent_run_id in self._native_run_ids else None

    def get_agent_run_local(self, agent_run_id: str) -> AgentRunRecord | None:
        self._ensure_open()
        return self._runs.get(agent_run_id)

    def append_event_local(self, event: StepEvent) -> None:
        self._ensure_open()
        if event.agent_run_id not in self._runs:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        values = self._events.setdefault(event.agent_run_id, [])
        if event not in values:
            values.append(event)

    def list_events_local(self, agent_run_id: str) -> list[StepEvent]:
        self._ensure_open()
        return list(self._events.get(agent_run_id, ()))

    def list_checkpoints_local(self, agent_run_id: str) -> list[AgentRunCheckpoint]:
        self._ensure_open()
        return [value.materialize() for value in self._checkpoints.get(agent_run_id, ())]

    def save_checkpoint_local(self, checkpoint: AgentRunCheckpoint) -> AgentRunCheckpoint:
        self._ensure_open()
        if checkpoint.agent_run_id not in self._runs:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        archive = self._message_archives.setdefault(checkpoint.agent_run_id, MessageArchive())
        frozen = _StagedCheckpoint.freeze(checkpoint, archive)
        values = self._checkpoints.setdefault(checkpoint.agent_run_id, [])
        if frozen != self._latest_checkpoints.get(checkpoint.agent_run_id) and frozen not in values:
            values.append(frozen)
            self._latest_checkpoints[checkpoint.agent_run_id] = frozen
        return replace(frozen.value)

    def latest_checkpoint_local(
        self,
        agent_run_id: str,
        *,
        include_interrupted: bool = False,
    ) -> AgentRunCheckpoint | None:
        self._ensure_open()
        latest = self._latest_checkpoints.get(agent_run_id)
        if latest is None or not include_interrupted and latest.value.state != "complete":
            return None
        return latest.materialize()

    def checkpoint_count_local(self, agent_run_id: str) -> int:
        return self._checkpoint_bases.get(agent_run_id, 0) + len(self._checkpoints.get(agent_run_id, ()))

    def trim_checkpoints_local(self, agent_run_id: str, *, checkpoint_offset: int) -> None:
        base = self._checkpoint_bases.get(agent_run_id, 0)
        values = self._checkpoints.get(agent_run_id, [])
        if not base <= checkpoint_offset <= base + len(values):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "checkpoint_trim_offset_outside_retained_range"},
            )
        del values[:checkpoint_offset - base]
        self._checkpoint_bases[agent_run_id] = checkpoint_offset

    def release_agent_run_local(self, agent_run_id: str) -> None:
        self._ensure_open()
        self._runs.pop(agent_run_id, None)
        self._native_run_ids.discard(agent_run_id)
        self._events.pop(agent_run_id, None)
        self._checkpoints.pop(agent_run_id, None)
        self._checkpoint_bases.pop(agent_run_id, None)
        self._latest_checkpoints.pop(agent_run_id, None)
        self._message_archives.pop(agent_run_id, None)
        self._interactions.pop(agent_run_id, None)
        self._interaction_dirty.pop(agent_run_id, None)
        self._prepared_interactions = {
            key for key in self._prepared_interactions if key[0] != agent_run_id
        }
        self._payloads.pop(agent_run_id, None)
        self._transcripts.pop(agent_run_id, None)

    def capture_projection_local(
        self,
        agent_run_id: str,
        offset: _ProjectionOffset,
    ) -> ExecutionProjectionBatch | None:
        self._ensure_open()
        run = self._runs.get(agent_run_id)
        if run is None:
            return None
        events = self._events.get(agent_run_id, ())
        checkpoints = self._checkpoints.get(agent_run_id, ())
        if offset.checkpoints < self._checkpoint_bases.get(agent_run_id, 0):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "projection_offset_precedes_retained_checkpoints"},
            )
        interactions = self._interactions.get(agent_run_id, ())
        dirty = self._interaction_dirty.get(agent_run_id, ())
        captured_interactions = tuple(
            interactions[sequence - interactions[0].model_request_seq]
            for sequence in sorted(dirty)
        ) if interactions else ()
        transcript = self.staged_transcript(agent_run_id)
        local_messages = () if transcript is None else transcript.messages
        payload_digests = {
            digest for interaction in captured_interactions for digest, _ in interaction.payload_dependencies()
        }
        payloads = tuple((digest, self.staged_payload(agent_run_id, digest)) for digest in sorted(payload_digests))
        target_message_index = offset.transcript_messages
        if transcript is not None:
            target_message_index = len(transcript.messages)
            if target_message_index < offset.transcript_messages:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "transcript_offset_exceeds_target"},
                )
            transcript = StagedTranscript(
                transcript.messages[offset.transcript_messages:],
                transcript.pending,
                transcript.pending_keys,
            )
        return ExecutionProjectionBatch(
            run,
            tuple(events[offset.events:]),
            _CheckpointSnapshot(tuple(checkpoints[offset.checkpoints - self._checkpoint_bases.get(agent_run_id, 0):])),
            offset.events,
            offset.checkpoints,
            len(events),
            self.checkpoint_count_local(agent_run_id),
            offset.transcript_messages,
            target_message_index,
            captured_interactions,
            offset.interactions,
            interactions[-1].model_request_seq if interactions else offset.interactions,
            transcript,
            payloads,
            local_messages,
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)

class InMemoryStepArchive(StagingAgentRunStore):
    def __init__(self, runtime_domain: PersistenceDomain) -> None:
        super().__init__()
        self._runtime_domain = runtime_domain

    @property
    def runtime_domain(self) -> PersistenceDomain:
        return self._runtime_domain

    async def sync_projection(
        self,
        run: AgentRunRecord,
        *,
        events: Sequence[StepEvent],
        checkpoints: Sequence[AgentRunCheckpoint],
        interactions: Sequence[ModelInteractionRecord] = (),
        execution_id: str | None = None,
        archive: PreparedArchive | None = None,
    ) -> None:
        del execution_id, archive
        self._ensure_open()
        async with self._lock:
            previous = self._runs.get(run.agent_run_id)
            if previous is not None and previous != run:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            interaction_values = self._interactions.get(run.agent_run_id, [])
            first_sequence = interaction_values[0].model_request_seq if interaction_values else 1
            pending_updates: dict[int, ModelInteractionRecord] = {}
            count = len(interaction_values)
            for interaction in interactions:
                index = interaction.model_request_seq - first_sequence
                if index < 0 or index > count:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "projection_sync_offset_outside_retained_range"},
                    )
                previous_interaction = pending_updates.get(index)
                if previous_interaction is None and index < len(interaction_values):
                    previous_interaction = interaction_values[index]
                if previous_interaction is not None:
                    previous_interaction.validate_successor(interaction)
                elif index == count:
                    count += 1
                pending_updates[index] = interaction
            self._runs[run.agent_run_id] = run
            event_values = self._events.setdefault(run.agent_run_id, [])
            for event in events:
                if event not in event_values:
                    event_values.append(event)
            for checkpoint in checkpoints:
                self.save_checkpoint_local(checkpoint)
            interaction_values = self._interactions.setdefault(run.agent_run_id, [])
            for index, interaction in pending_updates.items():
                if index == len(interaction_values):
                    interaction_values.append(interaction)
                else:
                    interaction_values[index] = interaction

    async def materialize_checkpoint(
        self,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
        *,
        execution_id: str | None = None,
    ) -> None:
        await self.sync_projection(
            run,
            events=(),
            checkpoints=(checkpoint,),
            interactions=(),
            execution_id=execution_id,
        )

    async def resolve_transcript_message_refs(
        self,
        refs: Sequence[TranscriptMessageRef],
    ) -> tuple[LoadedContextMessage, ...]:
        if not refs:
            return ()
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "step_archive", "reason": "context_references_require_state_archive"},
        )

    async def iter_messages(self, *, agent_run_id: str) -> AsyncIterator[object]:
        self._ensure_open()
        checkpoint = self._latest_checkpoints.get(agent_run_id)
        if checkpoint is not None:
            for message in checkpoint.value.messages:
                yield message

    async def transcript_message_count(self, agent_run_id: str) -> int:
        self._ensure_open()
        checkpoint = self._latest_checkpoints.get(agent_run_id)
        return 0 if checkpoint is None else len(checkpoint.value.messages)

    async def iter_message_range(
        self,
        *,
        agent_run_id: str,
        start: int,
        end: int,
    ) -> AsyncIterator[object]:
        if start < 0 or end < start:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._ensure_open()
        checkpoint = self._latest_checkpoints.get(agent_run_id)
        total = 0 if checkpoint is None else len(checkpoint.value.messages)
        if end > total:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "message_range_exceeds_transcript"},
            )
        if checkpoint is not None:
            for message in checkpoint.value.messages[start:end]:
                yield message

    async def load_model_context(self, *, agent_run_id: str) -> tuple[object, ...]:
        checkpoint = await self.latest_checkpoint(agent_run_id=agent_run_id, include_interrupted=True)
        return () if checkpoint is None else tuple(checkpoint.messages)

    async def prepare_relocated_interactions(
        self,
        interactions: Sequence[ModelInteractionRecord],
        resolved: Sequence[ResolvedModelInteraction],
        *, prepared: PreparedArchive | None = None,
    ) -> tuple[ModelInteractionRecord, ...]:
        def inline_context(messages: Sequence[ModelMessage]) -> ContextProjection:
            return ContextProjection(
                (
                    InlineContextBlock(
                        RuntimePayloadRef(
                            StoredPayload.inline_bytes(
                                encode_model_messages(tuple(messages))
                            ),
                            self._runtime_domain,
                        )
                    ),
                )
            )

        values: list[ModelInteractionRecord] = []
        for interaction, (request, response, envelope, client_requests, stream_responses) in pair_relocated_interactions(
            interactions, resolved,
        ):
            values.append(
                replace(
                    interaction,
                    request_context=None if request is None else inline_context(request),
                    request_envelope=None if envelope is None else RuntimePayloadRef(
                        StoredPayload.inline_bytes(envelope),
                        self._runtime_domain,
                    ),
                    response_context=(
                        None if response is None or (
                            self._runtime_domain is not PersistenceDomain.TRACE
                            and interaction.stream_attempts and interaction.status != "SUCCEEDED"
                        ) else inline_context(response)
                    ),
                    client_requests=await prepare_client_requests(
                        client_requests, self._runtime_domain,
                    ),
                    stream_attempts=None if interaction.stream_attempts is None else tuple(
                        replace(attempt, response_context=(
                            inline_context(partial)
                            if self._runtime_domain is PersistenceDomain.TRACE and partial is not None else None
                        )) for attempt, partial in zip(interaction.stream_attempts, stream_responses, strict=True)
                    ),
                )
            )
        return tuple(values)

    async def resolve_model_interaction(
        self,
        interaction: object,
        *,
        include_client_requests: bool = False,
        include_content: bool = True,
    ) -> ResolvedModelInteraction:
        if not isinstance(interaction, ModelInteractionRecord):
            raise TypeError("model interaction is invalid")
        interaction.validate_storage_domain(self._runtime_domain)
        client_requests = await resolve_client_requests(
            interaction.client_requests, self._runtime_domain,
        ) if include_client_requests else None
        if not include_content:
            return None, None, None, client_requests, (
                None if interaction.stream_attempts is None else tuple(None for _ in interaction.stream_attempts)
            )
        projections = (
            interaction.request_context, interaction.response_context,
            *(attempt.response_context for attempt in interaction.stream_attempts or ()),
        )
        checkpoint = None
        if (interaction.request_context is not None
                or any(isinstance(item, TranscriptSpanRef) for projection in projections
                       if projection is not None for item in projection.items)):
            checkpoint = await self.latest_checkpoint(
                agent_run_id=interaction.agent_run_id,
                include_interrupted=True,
            )
            if checkpoint is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "request_context_checkpoint_missing"},
                )

        def resolve(projection: ContextProjection) -> tuple[ModelMessage, ...]:
            values: list[ModelMessage] = []
            for item in projection.items:
                if isinstance(item, TranscriptSpanRef):
                    if checkpoint is None or item.start < 0 or item.end > len(checkpoint.messages):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_archive", "reason": "context_span_checkpoint_or_bounds_invalid"},
                        )
                    values.extend(checkpoint.messages[item.start : item.end])
                    continue
                payload = item.content.payload
                if payload.kind != "inline":
                    raise AIError(
                        ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                        safe_details={"phase": "step_archive", "reason": "referenced_payload_requires_state_archive"},
                    )
                raw = payload.decode()
                if not isinstance(raw, bytes):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "referenced_message_bytes_invalid"},
                    )
                values.extend(decode_model_messages(raw))
            return tuple(values)

        envelope = None if interaction.request_envelope is None else interaction.request_envelope.payload.decode()
        if envelope is not None and not isinstance(envelope, bytes):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "request_envelope_bytes_invalid"},
            )
        response = (
            None
            if interaction.response_context is None
            else resolve(interaction.response_context)
        )
        stream_responses = None if interaction.stream_attempts is None else tuple(
            None if attempt.response_context is None else resolve(attempt.response_context)
            for attempt in interaction.stream_attempts
        )
        request = None if interaction.request_context is None else resolve(interaction.request_context)
        return request, response, envelope, client_requests, stream_responses

    async def resolve_model_interactions(
        self,
        interactions: Sequence[object],
        *,
        include_client_requests: bool = False,
        include_content: bool = True,
    ) -> list[object]:
        return [
            await self.resolve_model_interaction(
                interaction, include_client_requests=include_client_requests, include_content=include_content,
            )
            for interaction in interactions
        ]


__all__ = ['StagingAgentRunStore', 'InMemoryStepArchive']
