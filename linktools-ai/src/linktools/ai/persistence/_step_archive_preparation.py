#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step archive interaction and checkpoint preparation owner."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
from pydantic_ai.messages import ModelMessage
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload
from ..model.messages import decode_model_messages, encode_model_messages
from ._transcript_staging import MessageArchive
from ._model_interaction import (
    StagedContextSpan,
    StagedContextInline,
    StagedContextProjection,
    StagedModelInteraction,
)
from ._archive import PreparedArchive
from .codec import (
    _decode_enveloped_domain,
    _decode_step_envelope,
)
from .contracts import (
    ArchivedContextBlock,
    ContextProjection,
    LoadedModelContext,
    ModelInteractionRecord,
    RuntimePayloadRef,
    StoredAgentRunCheckpoint,
    TranscriptChunk,
    TranscriptMessageRef,
    TranscriptOrigin,
    TranscriptSpanRef,
)
from ._history import TranscriptCapture
from ._model_client import prepare_client_requests
from ._message_root import NativeMessageRoot
from ._plan import PersistenceDomain
from ._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
)
from .state import (
    GroupRecordReader,
    StateGroupTransaction,
    StateStore,
    StoredRecord,
    RECORD_KEY_MAX_BYTES,
    active_state_scope,
    require_no_run_history_lock,
)
from ._step_archive_lock import LockOrderError, _held_run_history_locks
from ._step_projection_contracts import (
    PreparedAgentRunCheckpoint,
    PreparedAgentRunCheckpointBatch,
)

if TYPE_CHECKING:
    from ._step_archive import StateStepArchive


class _StepArchivePreparation:
    """Prepare interaction and checkpoint records with the archive's existing durable authority."""

    def __init__(self, archive: "StateStepArchive", default_archive_type: "type[StateStepArchive]") -> None:
        self._archive = archive
        self._default_archive_type = default_archive_type

    async def prepare_interactions(
        self,
        run: AgentRunRecord,
        interactions: Sequence[StagedModelInteraction],
        payload: Callable[[str], bytes],
        *,
        local_message_base: int = 0,
        local_message_count: int = 0,
        local_messages: Sequence[ModelMessage] = (),
        prepared: PreparedArchive,
        replay: bool = False,
        baseline: ContextProjection | None = None,
    ) -> tuple[ModelInteractionRecord, ...]:
        return await self._prepare_interactions(
            run, interactions, payload, local_message_base=local_message_base,
            local_message_count=local_message_count, local_messages=local_messages,
            prepared=prepared, replay=replay, baseline=baseline,
        )

    async def _prepare_interactions(
        self, run: AgentRunRecord, interactions: Sequence[StagedModelInteraction],
        payload: Callable[[str], bytes], *, local_message_base: int = 0,
        local_message_count: int = 0, local_messages: Sequence[ModelMessage] = (),
        prepared: PreparedArchive, replay: bool = False, baseline: ContextProjection | None = None,
        observed_records: Mapping[bytes, StoredRecord] | None = None,
        confirmed_interactions: Sequence[ModelInteractionRecord] = (),
    ) -> tuple[ModelInteractionRecord, ...]:
        values = tuple(
            replace(value, request_context=None, request_envelope_digest=None)
            if self._archive._runtime_domain is PersistenceDomain.TRACE and value.status == "RUNNING"
            else replace(value, response_context=None)
            if self._archive._runtime_domain is not PersistenceDomain.TRACE and value.stream_attempts and value.status != "SUCCEEDED"
            else value
            for value in interactions
        )
        if not values:
            return ()
        if local_message_base < 0 or local_message_count < 0:
            raise ValueError("local interaction transcript range is invalid")
        model_request_seqs: set[int] = set()
        external_refs: list[TranscriptMessageRef] = []
        for interaction in values:
            if (
                interaction.agent_run_id != run.agent_run_id
                or interaction.model_request_seq in model_request_seqs
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "interaction_owner_or_sequence_conflict"},
                )
            model_request_seqs.add(interaction.model_request_seq)
            for projection in (
                *((interaction.request_context,) if interaction.request_context is not None else ()),
                *(
                    ()
                    if interaction.response_context is None
                    else (interaction.response_context,)
                ),
                *(attempt.response_context for attempt in interaction.stream_attempts or ()
                  if attempt.response_context is not None),
            ):
                for item in projection.items:
                    if isinstance(item, StagedContextSpan):
                        if item.end > local_message_count:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "step_archive", "reason": "local_context_span_exceeds_message_count"},
                            )
                    elif isinstance(item, TranscriptSpanRef):
                        external_refs.extend(
                            TranscriptMessageRef(
                                item.source_domain,
                                item.owner_id,
                                index,
                            )
                            for index in range(item.start, item.end)
                        )
        resolved_external = dict(zip(
            external_refs,
            await self._archive._history.resolve_transcript_message_refs(tuple(external_refs)),
            strict=True,
        )) if external_refs else {}

        stored_interactions: dict[int, ModelInteractionRecord] = {}
        if replay:
            first, last = min(model_request_seqs), max(model_request_seqs)
            retained = {value.model_request_seq: value for value in confirmed_interactions
                        if value.agent_run_id == run.agent_run_id}
            if model_request_seqs <= retained.keys():
                # These immutable contexts were confirmed by this producer's last
                # publication. They are preparation inputs, never current CAS truth:
                # _sync_interactions_in_transaction still reads and validates the
                # authoritative successor before writing.
                stored_interactions = {seq: retained[seq] for seq in model_request_seqs}
            else:
                existing = await self._archive.list_model_interactions(
                    agent_run_id=run.agent_run_id,
                    after_model_request_seq=first - 1, limit=last - first + 1,
                )
                if any(not isinstance(value, ModelInteractionRecord) for value in existing):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "stored_interaction_projection_type_invalid"},
                    )
                stored_interactions = {value.model_request_seq: value for value in existing}
            # A confirmed DTO is not proof that its stored bytes remain intact.
            # Preserve content verification for hot and cold replay alike.
            await self._archive._history.load_projected_contexts(run.agent_run_id, tuple(
                projection for value in stored_interactions.values()
                for projection in (value.request_context, value.response_context,
                                   *(attempt.response_context for attempt in value.stream_attempts or ()))
                if projection is not None
            ))
        previous_projection = None
        if any(value.request_context is not None for value in values):
            if baseline is not None:
                previous_projection = baseline
            elif observed_records is None:
                previous_projection = await self._archive._history.load_projection(run.agent_run_id)
            else:
                record = observed_records.get(self._archive._history.projection_key(run.agent_run_id))
                previous_projection = (None if record is None else
                                       _decode_enveloped_domain(record.data, ContextProjection))
            if previous_projection is None:
                context = self._archive._context_baselines.get(run.agent_run_id)
                if (context is not None and isinstance(context.archive_root, NativeMessageRoot)
                        and context.archive_digest is not None):
                    previous_projection = ContextProjection((ArchivedContextBlock(
                        context.archive_root, context.archive_digest, len(encode_model_messages(context.model_messages())),
                    ),))

        async def prepare_context(
            projection: StagedContextProjection, *, extend: bool,
            stored: ContextProjection | None = None,
        ) -> ContextProjection:
            nonlocal previous_projection
            messages: list[ModelMessage] = []
            for item in projection.items:
                if isinstance(item, StagedContextSpan):
                    if item.end > len(local_messages):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_archive", "reason": "context_span_exceeds_local_messages"},
                        )
                    messages.extend(local_messages[item.start:item.end])
                elif isinstance(item, StagedContextInline):
                    messages.extend(decode_model_messages(payload(item.payload_digest)))
                elif isinstance(item, TranscriptSpanRef):
                    messages.extend(resolved_external[TranscriptMessageRef(
                        item.source_domain, item.owner_id, index,
                    )].message for index in range(item.start, item.end))
                else:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "context_span_kind_unsupported"},
                    )
            result = await self._archive._history.prepare_model_projection(messages, prepared,
                baseline=stored if stored is not None else previous_projection if extend else None)
            if extend:
                previous_projection = result
            return result

        result: list[ModelInteractionRecord] = []
        for staged in values:
            previous = stored_interactions.get(staged.model_request_seq)
            request_context = None if staged.request_context is None else await prepare_context(
                staged.request_context, extend=True,
                stored=None if previous is None else previous.request_context,
            )
            request_envelope = None if staged.request_envelope_digest is None else RuntimePayloadRef(
                StoredPayload.inline_json(json.loads(payload(staged.request_envelope_digest))),
                self._archive._runtime_domain,
            )
            response_context = None if staged.response_context is None else await prepare_context(
                staged.response_context, extend=False,
                stored=None if previous is None else previous.response_context,
            )
            result.append(
                ModelInteractionRecord(
                    staged.agent_run_id,
                    staged.step_index,
                    staged.model_request_seq,
                    staged.purpose,
                    staged.output_retry_index,
                    staged.model,
                    request_context,
                    request_envelope,
                    response_context,
                    staged.status,
                    staged.error_code,
                    staged.duration_ns,
                    staged.usage,
                    staged.started_at,
                    staged.finished_at,
                    staged.attachments,
                    await prepare_client_requests(
                        staged.client_requests, self._archive._runtime_domain, self._archive._history, prepared=prepared,
                    ),
                    None if staged.stream_attempts is None else tuple([
                        attempt.to_durable(
                            await prepare_context(attempt.response_context, extend=False)
                            if self._archive._runtime_domain is PersistenceDomain.TRACE and attempt.response_context is not None
                            else None
                        ) for attempt in staged.stream_attempts
                    ]),
                    reported_cache_read_tokens=staged.reported_cache_read_tokens,
                    reported_cache_write_tokens=staged.reported_cache_write_tokens,
                )
            )
        return tuple(result)

    async def relocate_conversation_checkpoint(
        self,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
    ) -> AgentRunCheckpoint:
        """Rebase one cumulative run checkpoint onto the conversation owner."""
        self._archive._ensure_open()
        require_no_run_history_lock(
            "StateStepArchive.relocate_conversation_checkpoint"
        )
        if self._archive._runtime_domain is not PersistenceDomain.CONVERSATION:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "checkpoint_relocation_requires_conversation"},
            )
        existing_run = await self._archive.get_agent_run(agent_run_id=run.agent_run_id)
        return await self._relocate_conversation_checkpoint(run, checkpoint, existing_run)

    async def conversation_preparation_record_keys(
        self, run: AgentRunRecord, checkpoint: AgentRunCheckpoint,
    ) -> Mapping[StateStore, tuple[bytes, ...]] | None:
        """Name the records a built-in conversation preparation can capture together."""
        self._archive._ensure_open()
        require_no_run_history_lock("StateStepArchive.conversation_preparation_record_keys")
        if (
            type(self._archive).relocate_conversation_checkpoint is not self._default_archive_type.relocate_conversation_checkpoint
            or type(self._archive).prepare_checkpoints is not self._default_archive_type.prepare_checkpoints
            or not isinstance(self._archive._store.storage_group, GroupRecordReader)
        ):
            return None
        if self._archive._runtime_domain is not PersistenceDomain.CONVERSATION:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "preparation_key_lookup_requires_conversation"},
            )
        content = await self._archive._history.content_archive(create=True)
        if content.store.storage_group is not self._archive._store.storage_group:
            return None
        keys = {self._archive._store: (self._archive._agent_run_key(run.agent_run_id),
                             self._archive._history.head_key(self._archive._history_id(run)))}
        values = tuple(("model-message", encode_model_messages((message,))) for message in checkpoint.messages)
        keys[content.store] = tuple(dict.fromkeys((*keys.get(content.store, ()),
                                                 *content.content_record_keys(values))))
        return keys

    async def prepare_conversation_checkpoint(
        self,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
        *,
        archive: PreparedArchive | None = None,
        observed_records: Mapping[StateStore, Mapping[bytes, StoredRecord | None]] | None = None,
    ) -> tuple[AgentRunCheckpoint, PreparedAgentRunCheckpointBatch]:
        """Relocate and prepare one conversation checkpoint from one metadata capture."""
        self._archive._ensure_open()
        require_no_run_history_lock("StateStepArchive.prepare_conversation_checkpoint")
        if observed_records is not None and active_state_scope() is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "captured_preparation_inside_state_scope"},
            )
        if (
            type(self._archive).relocate_conversation_checkpoint is not self._default_archive_type.relocate_conversation_checkpoint
            or type(self._archive).prepare_checkpoints is not self._default_archive_type.prepare_checkpoints
        ):
            if observed_records is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "captured_preparation_requires_sql_store"},
                )
            relocated = await self._archive.relocate_conversation_checkpoint(run, checkpoint)
            return relocated, await self._archive.prepare_checkpoints(run, (relocated,))
        if self._archive._runtime_domain is not PersistenceDomain.CONVERSATION:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "checkpoint_preparation_requires_conversation"},
            )
        run_key = self._archive._agent_run_key(run.agent_run_id)
        head_key = self._archive._history.head_key(self._archive._history_id(run))
        requests = (None if observed_records is not None
                    else await self._archive.conversation_preparation_record_keys(run, checkpoint))
        content = None
        content_keys: tuple[bytes, ...] = ()
        observed_content = None
        if observed_records is not None or requests is not None:
            content = await self._archive._history.content_archive(create=True)
            if observed_records is not None:
                owner_keys = {run_key, head_key}
                if (not isinstance(self._archive._store.storage_group, GroupRecordReader)
                        or content.store.storage_group is not self._archive._store.storage_group
                        or set(observed_records) != {self._archive._store, content.store}
                        or not owner_keys.issubset(observed_records[self._archive._store])
                        or (content.store is not self._archive._store and set(observed_records[self._archive._store]) != owner_keys)
                        or any(not isinstance(key, bytes) or not 1 <= len(key) <= RECORD_KEY_MAX_BYTES
                               or (record is not None and record.key != key)
                               for values in observed_records.values() for key, record in values.items())):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_archive", "reason": "captured_preparation_store_set_mismatch"},
                    )
                captured = {store: {key: value for key, value in values.items() if value is not None}
                            for store, values in observed_records.items()}
                content_keys = tuple(key for key in observed_records[content.store]
                                     if content.store is not self._archive._store or key not in owner_keys)
            else:
                assert requests is not None
                content_keys = tuple(key for key in requests[content.store] if key not in (run_key, head_key))
                async def capture(group: StateGroupTransaction):
                    if not isinstance(group, GroupRecordReader):
                        raise AIError(
                            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                            safe_details={"phase": "step_archive", "reason": "execution_projection_group_record_reader_required"},
                        )
                    return await group.get_records(requests)

                captured = await self._archive._store.storage_group.read_many(tuple(requests), capture)
            records = captured[self._archive._store]
            observed_content = {key: captured[content.store][key] for key in content_keys
                                if key in captured[content.store]}
        else:
            records = await self._archive._store.read(lambda transaction: transaction.get_records((run_key, head_key)))
        record = records.get(run_key)
        if record is not None:
            record = (await self._archive._project_run_records((record,)))[0]
        existing_run = None if record is None else _decode_step_envelope(record.data)
        relocated = await self._relocate_conversation_checkpoint(run, checkpoint, existing_run)
        # Existing runs validate checkpoint bodies and then recapture metadata.
        # A new run can consume this observation; publication still checks fresh records.
        archive = PreparedArchive() if archive is None else archive
        if existing_run is None and observed_content is not None:
            assert content is not None
            content.observe_content(archive, content_keys, observed_content)
        try:
            return relocated, await self._prepare_explicit_checkpoints(
                run, (relocated,), archive=archive,
                observed_records=records if existing_run is None else None,
            )
        finally:
            archive.clear_content_observation()

    async def checkpoint_publication_record_keys(
        self, run: AgentRunRecord, checkpoint: PreparedAgentRunCheckpoint,
    ) -> Mapping[StateStore, tuple[bytes, ...]]:
        content = await self._archive._history.content_archive(create=True)
        keys = {self._archive._store: (self._archive._agent_run_key(run.agent_run_id),
                              *self._archive._history.checkpoint_record_keys(checkpoint.owner_id, checkpoint.chunks))}
        keys[content.store] = tuple(dict.fromkeys((*keys.get(content.store, ()),
                                                *content.publication_record_keys(checkpoint.archive))))
        return keys

    async def _relocate_conversation_checkpoint(
        self,
        run: AgentRunRecord,
        checkpoint: AgentRunCheckpoint,
        existing_run: object | None,
    ) -> AgentRunCheckpoint:
        before = 0
        if existing_run is not None:
            if existing_run != run:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "relocated_run_record_mismatch"},
                )
            observed = await self._archive.latest_checkpoint(
                agent_run_id=run.agent_run_id,
                include_interrupted=True,
            )
            if not _conversation_relocated_checkpoint_matches(checkpoint, observed):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "relocated_checkpoint_projection_mismatch"},
                )
            before = len(checkpoint.messages)
        return replace(
            checkpoint,
            transcript_message_count_before=before,
        )

    async def prepare_checkpoints(
        self,
        run: AgentRunRecord,
        checkpoints: Sequence[AgentRunCheckpoint],
        *,
        observed_message_count: int | None = None,
        archive: PreparedArchive | None = None,
    ) -> PreparedAgentRunCheckpointBatch:
        self._archive._ensure_open()
        require_no_run_history_lock("StateStepArchive.prepare_checkpoints")
        return await self._prepare_checkpoints(
            run,
            checkpoints,
            observed_message_count=observed_message_count,
            archive=archive,
        )

    async def prepare_checkpoints_after_seal(
        self,
        run: AgentRunRecord,
        checkpoints: Sequence[AgentRunCheckpoint],
        *,
        observed_message_count: int | None = None,
        archive: PreparedArchive | None = None,
    ) -> PreparedAgentRunCheckpointBatch:
        return await self._prepare_checkpoints_after_seal(
            run, checkpoints, observed_message_count=observed_message_count, archive=archive,
        )

    async def _prepare_checkpoints_after_seal(
        self, run: AgentRunRecord, checkpoints: Sequence[AgentRunCheckpoint], *,
        observed_message_count: int | None = None, archive: PreparedArchive | None = None,
        observed_records: Mapping[bytes, StoredRecord] | None = None,
    ) -> PreparedAgentRunCheckpointBatch:
        self._archive._ensure_open()
        require_no_run_history_lock("StateStepArchive.prepare_checkpoints_after_seal")
        if active_state_scope() is not None or _held_run_history_locks.get():
            raise LockOrderError(
                "sealed checkpoint preparation requires no StateStore or run lock"
            )
        return await self._prepare_checkpoints(
            run,
            checkpoints,
            observed_message_count=observed_message_count,
            archive=archive, observed_records=observed_records,
        )

    async def _prepare_checkpoints(
        self,
        run: AgentRunRecord,
        checkpoints: Sequence[AgentRunCheckpoint],
        *,
        observed_message_count: int | None = None,
        archive: PreparedArchive | None = None,
        observed_records: Mapping[bytes, StoredRecord] | None = None,
    ) -> PreparedAgentRunCheckpointBatch:
        values = checkpoints
        if not values:
            if observed_message_count is not None:
                return PreparedAgentRunCheckpointBatch(
                    run.agent_run_id, (), 0, 0, observed_message_count,
                )
            head_owner = (
                self._archive._history_id(run)
                if self._archive._runtime_domain is PersistenceDomain.CONVERSATION
                else run.agent_run_id
            )
            if observed_records is None:
                head = await self._archive._history.get_head(head_owner)
            else:
                record = observed_records.get(self._archive._history.head_key(head_owner))
                head = None if record is None else self._archive._history.decode_head(record)
            return PreparedAgentRunCheckpointBatch(
                run.agent_run_id,
                (),
                0,
                0,
                observed_message_count if observed_message_count is not None else (0 if head is None else head.message_count),
            )
        return await self._prepare_explicit_checkpoints(
            run, values, observed_message_count=observed_message_count, archive=archive,
            observed_records=observed_records,
        )

    async def _prepare_explicit_checkpoints(
        self,
        run: AgentRunRecord,
        checkpoints: Sequence[AgentRunCheckpoint],
        *,
        observed_message_count: int | None = None,
        archive: PreparedArchive | None = None,
        observed_records: Mapping[bytes, StoredRecord] | None = None,
    ) -> PreparedAgentRunCheckpointBatch:
        owner_id = (
            self._archive._history_id(run)
            if self._archive._runtime_domain is PersistenceDomain.CONVERSATION
            else run.agent_run_id
        )
        head_key = self._archive._history.head_key(owner_id)
        run_key = self._archive._agent_run_key(run.agent_run_id)
        projection_key = self._archive._history.projection_key(owner_id)
        records = observed_records
        if records is None:
            records = await self._archive._store.read(lambda transaction: transaction.get_records((head_key, run_key, projection_key)))
        head_record = records.get(head_key)
        if head_record is not None:
            head = self._archive._history.decode_head(head_record)
        else:
            run_record = records.get(run_key)
            if run_record is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "checkpoint_run_has_no_transcript_head"},
                )
            head = self._archive._history.empty_head(owner_id)

        if observed_message_count is not None:
            if observed_message_count < head.message_count:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "observed_transcript_shorter_than_head"},
                )
            head = replace(head, message_count=observed_message_count)
        first_before = checkpoints[0].transcript_message_count_before
        if first_before is None or first_before > head.message_count:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "first_checkpoint_offset_exceeds_head"},
            )
        archive_base = (head.message_count - first_before
                        if self._archive._runtime_domain is PersistenceDomain.CONVERSATION else 0)
        target_message_count = head.message_count
        baseline = self._archive._context_baselines.get(run.agent_run_id, LoadedModelContext(()))
        baseline_messages = baseline.model_messages()
        message_archive = MessageArchive()
        baseline_snapshot = message_archive.snapshot(baseline_messages)
        prepared: list[PreparedAgentRunCheckpoint] = []
        archive = PreparedArchive() if archive is None else archive
        previous_projection = None
        previous_record = records.get(projection_key)
        if previous_record is not None:
            previous_projection = _decode_enveloped_domain(previous_record.data, ContextProjection)
        elif baseline.archive_root is not None and baseline.archive_digest is not None:
            previous_projection = ContextProjection((ArchivedContextBlock(
                baseline.archive_root, baseline.archive_digest, len(encode_model_messages(baseline_messages)),
            ),))

        for checkpoint in checkpoints:
            before = checkpoint.transcript_message_count_before
            incoming = message_archive.snapshot(checkpoint.messages)
            if (
                before is None
                or before > len(incoming)
                or archive_base + before > target_message_count
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_archive", "reason": "checkpoint_offset_outside_incoming_messages"},
                )
            delta = incoming[max(before, target_message_count - archive_base):]
            projection_messages = (
                message_archive.concatenate(baseline_snapshot, incoming)
                if checkpoint.context_messages is None
                else message_archive.snapshot(checkpoint.context_messages)
            )
            frontier = ()
            if previous_projection is not None and len(previous_projection.items) == 1:
                block = previous_projection.items[0]
                if (isinstance(block, ArchivedContextBlock) and block.root == baseline.archive_root
                        and block.raw_digest == baseline.archive_digest):
                    frontier = baseline.archive_frontier
            projection = await self._archive._history.prepare_model_projection(
                projection_messages, archive, baseline=previous_projection, baseline_frontier=frontier,
            )
            previous_projection = projection
            chunks = await self._prepare_captured_chunks(
                owner_id,
                TranscriptCapture(
                    target_message_count,
                    tuple(delta),
                    (TranscriptOrigin.RAW,) * len(delta),
                    head.quality,
                ),
                prepared=archive,
            )
            prepared.append(
                PreparedAgentRunCheckpoint(
                    owner_id,
                    StoredAgentRunCheckpoint(
                        run.agent_run_id,
                        checkpoint.step_index,
                        checkpoint.timestamp,
                        checkpoint.state,
                        projection,
                        archive_base + len(incoming),
                        checkpoint.context_messages is not None,
                        checkpoint.pending_request_index,
                        checkpoint.output_retries_used,
                    ),
                    chunks,
                    projection,
                    head.quality,
                    archive,
                    projection_messages,
                    delta if self._archive._runtime_domain is PersistenceDomain.CONVERSATION and delta else None,
                )
            )
            target_message_count += len(delta)

        return PreparedAgentRunCheckpointBatch(
            run.agent_run_id,
            tuple(prepared),
            0,
            0,
            target_message_count,
        )

    async def _prepare_captured_chunks(
        self,
        owner_id: str,
        capture: TranscriptCapture,
        *,
        message_index_offset: int = 0,
        prepared: PreparedArchive,
    ) -> tuple[TranscriptChunk, ...]:
        messages = capture.messages
        origins = capture.origins
        result: list[TranscriptChunk] = []
        offset = message_index_offset + capture.first_message_index
        start = 0
        while start < len(messages):
            origin = origins[start]
            end = start + 1
            while end < len(messages) and origins[end] is origin:
                end += 1
            result.extend(
                await self._archive._history.prepare_chunks(
                    owner_id,
                    messages[start:end],
                    first_message_index=offset,
                    origin=origin,
                    prepared=prepared,
                )
            )
            offset += end - start
            start = end
        return tuple(result)


def _conversation_relocated_checkpoint_matches(
    source: AgentRunCheckpoint,
    observed: AgentRunCheckpoint | None,
) -> bool:
    if observed is None:
        return False
    if (
        observed.agent_run_id != source.agent_run_id
        or observed.step_index != source.step_index
        or observed.agent_conversation_id != source.agent_conversation_id
        or observed.parent_agent_run_id != source.parent_agent_run_id
        or observed.agent_id != source.agent_id
        or observed.timestamp != source.timestamp
        or observed.state != source.state
        or observed.idempotency_key != source.idempotency_key
        or observed.pending_request_index != source.pending_request_index
        or observed.output_retries_used != source.output_retries_used
        or observed.context_messages != source.context_messages
    ):
        return False
    source_messages = tuple(source.messages)
    observed_messages = tuple(observed.messages)
    if not source_messages:
        return True
    return (
        len(observed_messages) >= len(source_messages)
        and observed_messages[-len(source_messages) :] == source_messages
    )
