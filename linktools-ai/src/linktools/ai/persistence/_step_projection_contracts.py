#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared step projection values and paging validation."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from pydantic_ai.messages import ModelMessage
from ..errors import AIError, ErrorCode
from ..session import SessionTurnCommit
from ._transcript_staging import MessageSnapshot, StagedTranscript
from ._model_interaction import StagedModelInteraction
from ._archive import PreparedArchive
from .contracts import (
    ContextProjection,
    HistoryQuality,
    ModelInteractionRecord,
    StoredAgentRunCheckpoint,
    TranscriptChunk,
    TranscriptOrigin,
)
from ._history import PreparedTranscriptObservation
from ._message_root import NativeMessageRoot
from ._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
    StepEvent,
)


@dataclass(slots=True)
class _ProjectionOffset:
    events: int = 0
    checkpoints: int = 0
    transcript_messages: int = 0
    interactions: int = 0
    request_projection: ContextProjection | None = None
    confirmed_interactions: tuple[ModelInteractionRecord, ...] = ()
    confirmed_interaction_producer: tuple[str, int] | None = None
    observation_task: asyncio.Task[None] | None = None
    observation_batch_size: int | None = None
    observation_flush_interval: float | None = None
    observation_execution_id: str | None = None
    observation_producer_generation: int | None = None
    graph_step_source: tuple[int, NativeMessageRoot, MessageSnapshot] | None = None
    graph_resumed_source: tuple[int, NativeMessageRoot, MessageSnapshot] | None = None

@dataclass(frozen=True, slots=True)
class ExecutionProjectionBatch:
    run: AgentRunRecord
    events: tuple[StepEvent, ...]
    checkpoints: Sequence[AgentRunCheckpoint]
    base_event_offset: int
    base_checkpoint_offset: int
    target_event_offset: int
    target_checkpoint_offset: int
    base_message_index: int
    target_message_index: int
    interactions: tuple[StagedModelInteraction, ...] = ()
    base_interaction_offset: int = 0
    target_interaction_offset: int = 0
    transcript: StagedTranscript | None = None
    payloads: tuple[tuple[str, bytes], ...] = ()
    local_messages: Sequence[ModelMessage] = ()

@dataclass(frozen=True, slots=True)
class PreparedAgentRunCheckpoint:
    owner_id: str
    stored: StoredAgentRunCheckpoint
    chunks: tuple[TranscriptChunk, ...]
    projection: ContextProjection
    history_quality: HistoryQuality = HistoryQuality.COMPLETE
    archive: PreparedArchive = field(default_factory=PreparedArchive)
    context_messages: Sequence[ModelMessage] = ()
    transcript_delta: MessageSnapshot | None = field(default=None, repr=False, compare=False)

@dataclass(frozen=True, slots=True)
class PreparedAgentRunCheckpointBatch:
    agent_run_id: str
    checkpoints: tuple[PreparedAgentRunCheckpoint, ...]
    target_event_offset: int
    target_checkpoint_offset: int
    target_transcript_message_count: int

    def __iter__(self):
        return iter(self.checkpoints)

    def __len__(self) -> int:
        return len(self.checkpoints)

    def __getitem__(self, index: int) -> PreparedAgentRunCheckpoint:
        return self.checkpoints[index]

    def session_turn_messages(
        self, commit: SessionTurnCommit, *, inherited_message_count: int,
    ) -> MessageSnapshot | None:
        """Return only locally prepared raw messages covering the exact committed range."""
        if len(self.checkpoints) != 1:
            return None
        checkpoint = self.checkpoints[0]
        if checkpoint.transcript_delta is None or not checkpoint.chunks:
            return None
        first = checkpoint.chunks[0].first_message_index
        end = first
        for chunk in checkpoint.chunks:
            if (chunk.owner_id != checkpoint.owner_id or chunk.origin is not TranscriptOrigin.RAW
                    or chunk.first_message_index != end or chunk.message_count <= 0):
                return None
            end += chunk.message_count
        if (end != self.target_transcript_message_count
                or inherited_message_count + first != commit.start_message_index
                or inherited_message_count + end != commit.end_message_index
                or len(checkpoint.transcript_delta) != end - first):
            return None
        return checkpoint.transcript_delta

@dataclass(frozen=True, slots=True)
class PreparedExecutionProjection:
    run: AgentRunRecord
    events: tuple[StepEvent, ...]
    checkpoints: tuple[PreparedAgentRunCheckpoint, ...]
    base_event_offset: int
    base_checkpoint_offset: int
    target_event_offset: int
    target_checkpoint_offset: int
    target_transcript_message_count: int
    durable_projection_digest: str = "empty"
    interactions: tuple["ModelInteractionRecord", ...] = ()
    base_interaction_offset: int = 0
    target_interaction_offset: int = 0
    observation: PreparedTranscriptObservation | None = None
    producer_generation: int | None = None

    archive: PreparedArchive = field(default_factory=PreparedArchive)

    @property
    def projection_digest(self) -> str:
        if not self.checkpoints:
            return self.durable_projection_digest
        return self.checkpoints[-1].projection.digest

@dataclass(frozen=True, slots=True)
class ExecutionTerminalSealPlan:
    execution_id: str
    binding_digest: str
    projections: tuple[PreparedExecutionProjection, ...]
    seal_tokens: tuple[tuple[str, str], ...]
    terminal_attempt_token: str = ""

    def token_for(self, agent_run_id: str) -> str:
        for candidate, token in self.seal_tokens:
            if candidate == agent_run_id:
                return token
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "step_archive", "reason": "terminal_seal_token_missing"},
        )

@dataclass(frozen=True, slots=True)
class CapturedExecutionProjection:
    """Immutable capture of one run's staged projection state."""

    run: AgentRunRecord
    events: tuple[StepEvent, ...]
    checkpoints: Sequence[AgentRunCheckpoint]
    base_event_offset: int
    base_checkpoint_offset: int
    target_event_offset: int
    target_checkpoint_offset: int
    interactions: tuple[StagedModelInteraction, ...] = ()
    base_interaction_offset: int = 0
    target_interaction_offset: int = 0
    transcript: StagedTranscript | None = None
    base_message_index: int = 0
    target_message_index: int = 0
    producer_generation: int | None = None
    payloads: tuple[tuple[str, bytes], ...] = ()
    local_messages: Sequence[ModelMessage] = ()

def _validate_interaction_page(
    after_model_request_seq: int | None,
    limit: int | None,
) -> None:
    if after_model_request_seq is not None and (
        isinstance(after_model_request_seq, bool)
        or not isinstance(after_model_request_seq, int)
        or after_model_request_seq < 0
    ):
        raise ValueError("interaction sequence must be non-negative")
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("interaction limit must be positive")


__all__ = ['ExecutionProjectionBatch', 'PreparedAgentRunCheckpoint', 'PreparedAgentRunCheckpointBatch', 'PreparedExecutionProjection', 'ExecutionTerminalSealPlan', 'CapturedExecutionProjection']
