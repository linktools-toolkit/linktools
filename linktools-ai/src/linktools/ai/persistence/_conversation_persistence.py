#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conversation-owned archive access and committed model-context selection."""

from collections.abc import AsyncIterator

from pydantic_ai.messages import ModelRequest, ModelResponse

from ..errors import AIError, ErrorCode
from ..core import PersistenceDomain
from ..storage import StoredPayload
from .contracts import (
    ConversationHistoryRecord,
    ConversationHistoryRepository,
    LoadedContextMessage,
    LoadedModelContext,
    TranscriptHeadRecord,
)
from ._staging_step_archive import InMemoryStepArchive
from ._step_archive import StateStepArchive
from ._step_contracts import AgentRunStore


class ConversationPersistence:
    """Own conversation data access independently from execution coordination."""

    def __init__(self, archive: AgentRunStore | None) -> None:
        self.archive = archive

    async def read_conversation_payload(self, payload: StoredPayload) -> bytes:
        archive = self.archive
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "conversation_archive", "reason": "conversation_payload_archive_missing"},
            )
        return await archive.transcript_repository.read_payload(payload)

    async def read_execution_payload(self, payload: StoredPayload) -> bytes:
        archive = self.archive
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "conversation_archive", "reason": "execution_payload_archive_missing"},
            )
        return await archive.transcript_repository.read_payload(
            payload, source_domain=PersistenceDomain.EXECUTION,
        )

    async def iter_session_messages(
        self,
        history_id: str,
        *,
        tenant_id: str,
    ) -> AsyncIterator[object]:
        archive = self.archive
        if not isinstance(archive, StateStepArchive):
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "conversation_archive", "reason": "conversation_message_archive_missing"},
            )
        async for message in archive.transcript_repository.iter_session_messages(
            history_id,
            tenant_id=tenant_id,
        ):
            yield message


    def iter_conversation_messages(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
    ) -> AsyncIterator[object]:
        return self._iter_conversation_messages(
            history_id=history_id,
            agent_run_id=agent_run_id,
            tenant_id=tenant_id,
        )


    async def _iter_conversation_messages(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
    ) -> AsyncIterator[object]:
        archive = self.archive
        if isinstance(archive, StateStepArchive):
            if history_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_history", "reason": "conversation_history_identity_missing"},
                )
            async for message in archive.iter_session_messages(
                history_id,
                tenant_id=tenant_id,
            ):
                yield message
            return
        if isinstance(archive, InMemoryStepArchive):
            async for message in archive.iter_messages(agent_run_id=agent_run_id):
                yield message
            return
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "conversation_archive", "reason": "transcript_iteration_archive_missing"},
        )


    async def committed_conversation_message_count(
        self, *, history_id: str | None, agent_run_id: str, tenant_id: str,
    ) -> int:
        archive = self.archive
        if isinstance(archive, StateStepArchive):
            if history_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_history", "reason": "committed_history_identity_missing"},
                )
            return await archive.committed_session_message_count(history_id,
                agent_run_id=agent_run_id, tenant_id=tenant_id)
        if isinstance(archive, InMemoryStepArchive):
            return await archive.transcript_message_count(agent_run_id)
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "conversation_archive", "reason": "transcript_count_archive_missing"},
        )

    async def conversation_message_count(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
    ) -> int:
        archive = self.archive
        if isinstance(archive, StateStepArchive):
            if history_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_history", "reason": "message_count_history_identity_missing"},
                )
            return await archive.session_message_count(
                history_id,
                tenant_id=tenant_id,
            )
        if isinstance(archive, InMemoryStepArchive):
            return await archive.transcript_message_count(agent_run_id)
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "conversation_archive", "reason": "session_transcript_count_archive_missing"},
        )


    def iter_conversation_message_range(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
        start: int,
        end: int,
        history_capture: tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord] | None = None,
    ) -> AsyncIterator[object]:
        return self._iter_conversation_message_range(
            history_id=history_id,
            agent_run_id=agent_run_id,
            tenant_id=tenant_id,
            start=start,
            end=end,
            history_capture=history_capture,
        )


    async def _iter_conversation_message_range(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
        start: int,
        end: int,
        history_capture: tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord] | None = None,
    ) -> AsyncIterator[object]:
        archive = self.archive
        if isinstance(archive, StateStepArchive):
            if history_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_history", "reason": "message_range_history_identity_missing"},
                )
            source = (
                archive.iter_session_message_range(
                    history_id, tenant_id=tenant_id, start=start, end=end,
                ) if history_capture is None else
                archive.transcript_repository.iter_session_message_range(
                    history_id, tenant_id=tenant_id, start=start, end=end,
                    history_capture=history_capture,
                )
            )
            async for message in source:
                yield message
            return
        if isinstance(archive, InMemoryStepArchive):
            async for message in archive.iter_message_range(
                agent_run_id=agent_run_id,
                start=start,
                end=end,
            ):
                yield message
            return
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "conversation_archive", "reason": "session_transcript_iteration_archive_missing"},
        )


    async def load_committed_conversation_context(
        self,
        *,
        agent_run_id: str,
        checkpoint_sequence: int | None,
        projection_digest: str | None,
        tenant_id: str,
        include_content: bool = True,
    ) -> LoadedModelContext:
        archive = self.archive
        if isinstance(archive, StateStepArchive):
            if checkpoint_sequence is None or projection_digest is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "conversation_history", "reason": "committed_context_checkpoint_metadata_missing"},
                )
            return await archive.load_committed_session_model_context(
                agent_run_id=agent_run_id,
                checkpoint_sequence=checkpoint_sequence,
                projection_digest=projection_digest,
                tenant_id=tenant_id,
                include_content=include_content,
            )
        if isinstance(archive, InMemoryStepArchive):
            if not include_content:
                return LoadedModelContext(())
            values = await archive.load_model_context(agent_run_id=agent_run_id)
            return LoadedModelContext(
                tuple(
                    LoadedContextMessage(value, None)
                    for value in values
                    if isinstance(value, (ModelRequest, ModelResponse))
                )
            )
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "conversation_archive", "reason": "session_transcript_materialization_archive_missing"},
        )


    async def load_conversation_model_context(
        self,
        *,
        agent_run_id: str,
        tenant_id: str,
        checkpoint_sequence: int | None = None,
        projection_digest: str | None = None,
    ) -> tuple[object, ...]:
        context = await self.load_committed_conversation_context(
            agent_run_id=agent_run_id,
            checkpoint_sequence=checkpoint_sequence,
            projection_digest=projection_digest,
            tenant_id=tenant_id,
        )
        return context.model_messages()
