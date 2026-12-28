#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conversation checkpoint preparation, cursor and timeline contracts."""

from dataclasses import replace
from ..errors import AIError, ErrorCode
from ..storage import sql_observation_phase
from ._archive import PreparedArchive
from .contracts import (
    ConversationCursor,
    ConversationHistoryRecord,
    ConversationHistoryRepository,
    SessionRepository,
)
from ._conversation_repositories import ConversationHistoryRepositoryImpl
from ._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
)
from ._step_projection_contracts import (
    PreparedAgentRunCheckpoint,
    PreparedAgentRunCheckpointBatch,
)
from ._step_archive import StateStepArchive
from .state import (
    GroupRecordReader,
    StateGroupTransaction,
)


def _timeline_turn_message_range(
    history: ConversationHistoryRecord,
    prepared: PreparedAgentRunCheckpointBatch,
    expected_cursor: ConversationCursor | None,
) -> tuple[int, int]:
    if not prepared.checkpoints:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "checkpoints_disabled_for_requested_message_range"},
        )
    local_start = min(
        (chunk.first_message_index for chunk in prepared.checkpoints[0].chunks),
        default=None,
    )
    end = history.inherited_message_count + prepared.target_transcript_message_count
    if local_start is not None:
        start = history.inherited_message_count + local_start
    elif expected_cursor is None:
        if history.inherited_message_count != 0:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "inherited_messages_on_new_checkpoint_history"},
            )
        start = 0
    elif expected_cursor.message_count is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "checkpoint_cursor_message_count_missing"},
        )
    else:
        start = expected_cursor.message_count
    if end <= start:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_commit", "reason": "checkpoint_message_range_empty_or_reversed"},
        )
    return start, end


class ConversationCheckpointCommands:
    """Shared conversation checkpoint preparation and verified cursor publication."""

    def __init__(
        self, conversation: SessionRepository | None,
        history: ConversationHistoryRepository | None, *, namespace: str, tenant_id: str,
    ) -> None:
        self._conversation = conversation
        self.history_repository = history
        self._namespace = namespace
        self._tenant_id = tenant_id

    @staticmethod
    def pin_cursor(
        cursor: ConversationCursor, prepared: PreparedAgentRunCheckpoint, sequence: int,
    ) -> ConversationCursor:
        return replace(cursor, checkpoint_sequence=sequence, projection_digest=prepared.stored.projection_digest)

    async def readback_cursor(
        self, archive: StateStepArchive, cursor: ConversationCursor, prepared: PreparedAgentRunCheckpoint,
    ) -> ConversationCursor:
        sequence = await archive.latest_checkpoint_sequence(agent_run_id=cursor.agent_run_id)
        stored = await archive.checkpoint_at_sequence(
            agent_run_id=cursor.agent_run_id, checkpoint_sequence=sequence,
        )
        if stored != prepared.stored:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "pinned_conversation_cursor_checkpoint_differs"},
            )
        return self.pin_cursor(cursor, prepared, sequence)

    async def confirm_context(
        self, archive: StateStepArchive, cursor: ConversationCursor, prepared: PreparedAgentRunCheckpoint,
        *, archive_records: PreparedArchive | None = None,
    ) -> None:
        if cursor.history_id is None or cursor.message_count is None or cursor.checkpoint_sequence is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_cursor_missing_history_message_or_checkpoint_position"},
            )
        await archive.confirm_session_context(
            checkpoint_sequence=cursor.checkpoint_sequence, prepared=prepared, archive_records=archive_records,
        )

    @sql_observation_phase("persistence.terminal.checkpoint_prepare")
    async def prepare_checkpoint(
        self,
        owner: StateStepArchive,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
        history_id: str,
        *,
        archive: PreparedArchive | None = None,
    ) -> tuple[AgentRunCheckpoint, PreparedAgentRunCheckpointBatch, ConversationHistoryRecord | None]:
        await owner.prepare_run_registration(run)
        history_owner = self.history_repository
        if history_owner is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "conversation_checkpoint_history_owner_missing"},
            )
        preparation_keys = None
        if (type(history_owner) is ConversationHistoryRepositoryImpl
                and history_owner.namespace == self._namespace and history_owner.tenant_id == self._tenant_id
                and history_owner.state_store is self._conversation.state_store
                and history_owner.state_store is owner.state_store):
            preparation_keys = await owner.conversation_preparation_record_keys(run, checkpoint)
        if preparation_keys is None:
            relocated, prepared = await owner.prepare_conversation_checkpoint(run, checkpoint, archive=archive)
            history = await history_owner.get(history_id, tenant_id=self._tenant_id)
        else:
            requests = dict(preparation_keys)
            requests[history_owner.state_store] = tuple(dict.fromkeys((
                *requests.get(history_owner.state_store, ()), history_owner.history_record_key(history_id),
            )))

            async def capture_preparation(group: StateGroupTransaction):
                if not isinstance(group, GroupRecordReader):
                    raise AIError(
                        ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                        safe_details={"phase": "runtime_state_commands", "reason": "group_record_reader_required_for_capture"},
                    )
                captured = await group.get_records(requests)
                descriptor = await history_owner.get_in_transaction(
                    group.transaction(history_owner.state_store), history_id, tenant_id=self._tenant_id,
                )
                observed = {store: {key: captured[store].get(key) for key in keys}
                            for store, keys in preparation_keys.items()}
                return descriptor, observed

            history, observed_records = await owner.state_store.storage_group.read_many(
                tuple(requests), capture_preparation,
            )
            relocated, prepared = await owner.prepare_conversation_checkpoint(
                run, checkpoint, archive=archive, observed_records=observed_records,
            )
        return relocated, prepared, history

__all__ = ["ConversationCheckpointCommands"]
