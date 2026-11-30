#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical transcript chunks and bounded context projections."""

import hashlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar
from datetime import datetime, timezone

from linktools.core import environ
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturnPart

from ..model.attachments import read_attachment_payload
from ..errors import AIError, ErrorCode
from ..core import canonical_json_bytes
from ..storage import ObjectRef, ObjectStore, StoredPayload, read_object
from ..model.messages import combine_model_message_payloads, decode_model_message_payloads, decode_model_messages, encode_model_messages
from ._archive import ArchiveRoot, ContentArchive, PreparedArchive
from ._transcript_staging import MessageArchive
from ._message_root import NativeMessageRoot
from .codec import (
    _decode_enveloped_domain,
    _encode_persisted_domain,
    decode_envelope,
    encode_envelope,
)
from .contracts import (
    ContextProjection,
    ConversationHistoryRecord,
    ConversationHistoryRepository,
    HistoryQuality,
    InlineContextBlock,
    ArchivedContextBlock,
    LoadedContextMessage,
    LoadedModelContext,
    RuntimePayloadRef,
    TranscriptChunk,
    TranscriptHeadRecord,
    TranscriptMessageRef,
    TranscriptOrigin,
    TranscriptOwnerDomain,
    TranscriptSeekDimension,
    TranscriptSeekRecord,
    TranscriptSpanRef,
)
from ._history_index import (
    resolve_history_range_lazy,
)
from ._payload import decode_payload_bytes
from ._conversation_repositories import ConversationHistoryRepositoryImpl
from ._plan import PersistenceDomain
from .state import (
    FactQuery,
    FactReader,
    RecordQuery,
    RecordReplacement,
    StateStore,
    StateStorageGroup,
    StateTransaction,
    StoredFact,
    StoredRecord,
    active_state_scope,
    record_key,
    require_no_run_history_lock,
    stream_key,
)

if TYPE_CHECKING:
    from ._step_store import SqlStepStore


_logger = environ.get_logger("ai.runtime.state.history")
_CHUNK_TARGET = 256 * 1024
_TRANSCRIPT_PAGE_SIZE = 64
_TRANSCRIPT_CHUNK_MAX_MESSAGES = 64
_TRANSCRIPT_SEEK_BLOCK = 128
_ValueT = TypeVar("_ValueT")


def _exact_message_signature(message: ModelMessage) -> bytes:
    """Full canonical serialization including timestamp, for exact-content proof."""
    return encode_model_messages((message,))


@dataclass(frozen=True, slots=True)
class TranscriptCapture:
    first_message_index: int
    messages: tuple[ModelMessage, ...]
    origins: tuple[TranscriptOrigin, ...]
    quality: HistoryQuality


@dataclass(frozen=True, slots=True)
class _PendingPart:
    key: str
    source_part: object
    chunk: TranscriptChunk
    signature_size: int
    signature_digest: bytes

    @classmethod
    def from_message(cls, key: str, message: ModelMessage, chunk: TranscriptChunk) -> "_PendingPart":
        signature = _exact_message_signature(message)
        return cls(key, message.parts[0], chunk, len(signature), hashlib.sha256(signature).digest())

    def matches(self, message: ModelMessage) -> bool:
        signature = _exact_message_signature(message)
        return len(signature) == self.signature_size and hashlib.sha256(signature).digest() == self.signature_digest


@dataclass(frozen=True, slots=True)
class PreparedTranscriptObservation:
    owner_id: str
    base_message_count: int
    target_message_count: int
    chunks: tuple[TranscriptChunk, ...]
    base_storage_revision: int
    pending: RuntimePayloadRef | None
    pending_parts: tuple[_PendingPart, ...]
    new_pending_parts: tuple[StoredFact, ...]
    archive: PreparedArchive


@dataclass(frozen=True, slots=True)
class _PendingCache:
    message_index: int
    storage_revision: int
    pending: RuntimePayloadRef | None
    parts: tuple[_PendingPart, ...]


@dataclass(frozen=True, slots=True)
class _HistorySegment:
    history_id: str
    start: int
    end: int
    observed_head: TranscriptHeadRecord | None
    initial_facts: tuple[StoredFact, ...] | None = None
    initial_load: Callable[[], Awaitable[tuple[tuple[ModelMessage, ...], ...]]] | None = None


@dataclass(frozen=True, slots=True)
class _HistoryResolution:
    segments: tuple[_HistorySegment, ...]


class TranscriptRepository:
    """Persist lossless transcript chunks and read the active context view."""

    def __init__(
        self,
        store: StateStore,
        *,
        object_store: ObjectStore | None,
        archive_object_store: ObjectStore | None = None,
        archive_object_reader: Callable[[ObjectRef], Awaitable[bytes]] | None = None,
        namespace: str,
        tenant_id: str,
        runtime_domain: PersistenceDomain,
        context_sources: Mapping[PersistenceDomain, "TranscriptRepository"] | None = None,
        history_repository: "ConversationHistoryRepository | None" = None,
        object_reader: "Callable[[PersistenceDomain, ObjectRef], Awaitable[bytes]] | None" = None,
    ) -> None:
        self._store = store
        self._object_store = object_store
        self._archive_object_store = object_store if archive_object_store is None else archive_object_store
        self._object_reader = object_reader
        self._archive_object_reader = archive_object_reader
        self._namespace = namespace
        self._tenant_id = tenant_id
        self._runtime_domain = runtime_domain
        self._context_sources = dict(context_sources or {})
        self._history_repository = history_repository
        self._pending_cache: dict[str, _PendingCache] = {}
        self._content_archive: ContentArchive | None = None
        self._native_messages: SqlStepStore | None = None


    async def content_archive(self, *, create: bool = False, best_effort: bool = False) -> ContentArchive:
        if self._content_archive is None:
            group = self._store.storage_group
            if not isinstance(group, StateStorageGroup):
                raise AIError(
                    ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                    safe_details={"phase": "transcript_repository", "reason": "content_archive_storage_group_missing"},
                )
            opened = group.opened_archive
            if opened is None and active_state_scope() is None:
                from ._sql import SqlStateStorageGroup

                if best_effort and isinstance(group, SqlStateStorageGroup):
                    opened = await group.open_archive(create=create, sqlite_nowait=True)
                else:
                    opened = await group.open_archive(create=create)
            if opened is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "content_archive_missing"},
                )
            scope, store = opened
            self._content_archive = ContentArchive(store, scope, namespace=self._namespace,
                tenant_id=self._tenant_id, object_store=self._archive_object_store,
                object_reader=self._archive_object_reader)
        if self._native_messages is not None:
            self._native_messages.bind_message_archive(self._content_archive)
        return self._content_archive

    async def read_content(
        self, capture: Callable[[], Awaitable[_ValueT]], *, stores: Sequence[StateStore] = (),
    ) -> _ValueT:
        """Capture owner records and their content metadata in one group snapshot.

        The callback returns captured data or a loader; object I/O and decoding
        belong after this operation, outside the storage transaction.
        """
        require_no_run_history_lock("TranscriptRepository.read_content")
        group = self._store.storage_group
        sources = tuple(dict.fromkeys((self, *(source for source in self._context_sources.values()
                                              if source._store.storage_group is group))))
        opened = group.opened_archive
        if opened is None and active_state_scope() is None:
            opened = await group.open_archive()
        members = list(stores)
        for source in sources:
            members.append(source._store)
            if opened is not None:
                archive = await source.content_archive()
                members.append(archive.store)
            if (source._history_repository is not None
                    and source._history_repository.state_store.storage_group is group):
                members.append(source._history_repository.state_store)
        return await group.read_many(tuple(dict.fromkeys(members)), lambda _group: capture())

    def bind_native_message_store(self, store: "SqlStepStore") -> None:
        """Use only the producer bound to this exact physical SQL group."""
        from ._sql import SqlStateStore
        from ._step_store import SqlStepStore

        if (type(store) is not SqlStepStore or not isinstance(self._store, SqlStateStore)
                or store.storage_context.engine is not self._store.context.engine
                or store.store_key != SqlStepStore.scope_key(namespace=self._namespace, tenant_id=self._tenant_id)):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        self._native_messages = store
        if self._content_archive is not None:
            store.bind_message_archive(self._content_archive)

    async def publish_native_archive(
        self, transaction: StateTransaction, prepared: PreparedArchive, *, owner_written: bool,
    ) -> None:
        if prepared.native_messages and owner_written:
            archive = await self.content_archive()
            await archive.publish_native(transaction, prepared)

    async def publish_archive(self, prepared: PreparedArchive) -> None:
        if not prepared.records:
            return
        archive = await self.content_archive()
        await archive.store.mutate(lambda transaction: archive.publish(transaction, prepared, native=False))

    @property
    def runtime_domain(self) -> PersistenceDomain:
        return self._runtime_domain

    def accepts_history_capture(self, repository: ConversationHistoryRepository) -> bool:
        """Bind captured branch metadata to this transcript's logical store owner."""
        return (
            type(repository) is ConversationHistoryRepositoryImpl
            and repository is self._history_repository
            and repository.state_store is self._store
            and repository.namespace == self._namespace
            and repository.tenant_id == self._tenant_id
            and self._runtime_domain is PersistenceDomain.CONVERSATION
        )

    @property
    def _owner_domain(self) -> TranscriptOwnerDomain:
        try:
            return TranscriptOwnerDomain(self._runtime_domain.value)
        except ValueError as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_owner_domain_invalid"},
            ) from error

    async def get_head(self, owner_id: str) -> TranscriptHeadRecord | None:
        """Read the typed transcript head without legacy fallback."""
        require_no_run_history_lock("TranscriptRepository.get_head")
        stored = await self._store.read(
            lambda transaction: transaction.get_record(self._head_key(owner_id))
        )
        return None if stored is None else self._decode_head(stored)

    async def create_head(self, owner_id: str) -> TranscriptHeadRecord:
        """Create an empty transcript head as part of owner admission."""
        require_no_run_history_lock("TranscriptRepository.create_head")
        return await self._store.mutate(
            lambda transaction: self.create_head_in_transaction(transaction, owner_id)
        )

    def empty_head(self, owner_id: str) -> TranscriptHeadRecord:
        """Return the empty baseline used by a first-write prepare."""
        return TranscriptHeadRecord(
            self._owner_domain,
            owner_id,
            0,
            0,
            HistoryQuality.COMPLETE,
        )

    def empty_head_record(self, owner_id: str) -> StoredRecord:
        """Return the canonical stored record for an empty transcript head."""
        return self._new_head_record(self.empty_head(owner_id))

    async def create_head_in_transaction(
        self,
        transaction: StateTransaction,
        owner_id: str,
    ) -> TranscriptHeadRecord:
        key = self._head_key(owner_id)
        existing = await transaction.get_record(key)
        if existing is not None:
            return self._decode_head(existing)
        head = self.empty_head(owner_id)
        await transaction.insert_record(self.empty_head_record(owner_id))
        return head

    async def get_head_in_transaction(
        self,
        transaction: StateTransaction,
        owner_id: str,
    ) -> tuple[TranscriptHeadRecord, StoredRecord] | None:
        stored = await transaction.get_record(self._head_key(owner_id))
        return None if stored is None else (self._decode_head(stored), stored)

    def _decode_head(self, record: StoredRecord) -> TranscriptHeadRecord:
        if record.kind != "transcript_head":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_head_record_kind_mismatch"},
            )
        try:
            head = _decode_enveloped_domain(record.data, TranscriptHeadRecord)
        except AIError:
            raise
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_head_decode_failed"},
            ) from error
        if head.owner_domain is not self._owner_domain:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_head_owner_domain_mismatch"},
            )
        return head

    def decode_head(self, record: StoredRecord) -> TranscriptHeadRecord:
        """Decode one stored typed head for batched metadata reads."""
        return self._decode_head(record)

    def _new_head_record(self, head: TranscriptHeadRecord) -> StoredRecord:
        key = self._head_key(head.owner_id)
        return StoredRecord(
            key,
            None,
            None,
            "transcript_head",
            key,
            None,
            0,
            None,
            0,
            None,
            encode_envelope(
                {"type": "transcript_head", "payload": _encode_persisted_domain(head)}
            ),
        )

    async def capture_pending_in_transaction(
        self,
        transaction: StateTransaction,
        head: TranscriptHeadRecord,
    ) -> tuple[tuple[TranscriptChunk, ...], tuple[str, ...]]:
        return await self._capture_pending_suffix(transaction, head, ())

    async def _capture_pending_suffix(
        self,
        transaction: StateTransaction,
        head: TranscriptHeadRecord,
        known_keys: tuple[str, ...],
    ) -> tuple[tuple[TranscriptChunk, ...], tuple[str, ...]]:
        chunks: list[TranscriptChunk] = []
        keys: list[str] = []
        seen_keys = set(known_keys)
        start = len(known_keys)
        while start + len(chunks) < head.pending_part_count:
            facts = await transaction.list_facts(FactQuery(
                self._pending_stream(head.owner_id, head.message_count),
                after_sequence=start + len(chunks),
                limit=min(_TRANSCRIPT_PAGE_SIZE, head.pending_part_count - start - len(chunks)),
            ))
            if not facts:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "pending_suffix_facts_missing"},
                )
            for fact in facts:
                if (
                    fact.kind != "transcript_pending_part"
                    or fact.owner_key != self._head_key(head.owner_id)
                    or fact.sequence != start + len(chunks) + 1
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "pending_suffix_fact_sequence_or_owner_mismatch"},
                    )
                key = decode_envelope(fact.data).value.get("pending_key")
                self._require_pending_key(key)
                chunk = self.decode_chunk(fact)
                if (
                    not isinstance(key, str) or not key or key in seen_keys
                    or chunk.owner_id != head.owner_id
                    or chunk.first_message_index != head.message_count
                    or chunk.message_count != 1
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "pending_suffix_chunk_or_key_invalid"},
                    )
                chunks.append(chunk)
                keys.append(key)
                seen_keys.add(key)
        return tuple(chunks), tuple(keys)

    async def read_pending_message(
        self, pending: RuntimePayloadRef, parts: Sequence[TranscriptChunk],
    ) -> ModelMessage:
        load = await self.read_content(lambda: self.capture_pending_message(pending, parts))
        return await load()

    async def capture_pending_message(
        self, pending: RuntimePayloadRef, parts: Sequence[TranscriptChunk],
    ) -> Callable[[], Awaitable[ModelMessage]]:
        if pending.source_domain is not self._runtime_domain:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "pending_message_source_domain_mismatch"},
            )
        load_parts = await self._capture_chunk_ranges(tuple((part, 0, part.message_count) for part in parts))

        async def load() -> ModelMessage:
            shells = decode_model_messages(await self._read_payload(pending.payload))
            if len(shells) != 1 or shells[0].parts:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "pending_message_shell_invalid"},
                )
            shell = shells[0]
            values = []
            for messages in await load_parts():
                if len(messages) != 1 or type(messages[0]) is not type(shell) or len(messages[0].parts) != 1:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "pending_part_message_shape_mismatch"},
                    )
                values.extend(messages[0].parts)
            return replace(shell, parts=values)

        return load

    async def load_pending(
        self,
        head: TranscriptHeadRecord,
    ) -> tuple[ModelMessage | None, tuple[str, ...]]:
        if head.pending is None:
            return None, ()

        async def capture():
            parts, keys = await self._store.read(
                lambda transaction: self.capture_pending_in_transaction(transaction, head)
            )
            return keys, await self.capture_pending_message(head.pending, parts)

        keys, load = await self.read_content(capture)
        return await load(), keys

    @classmethod
    def _part_message(cls, message: ModelMessage, part: object) -> ModelMessage:
        timestamp = datetime(1970, 1, 1, tzinfo=timezone.utc)
        if isinstance(message, ModelRequest):
            return ModelRequest(parts=[part], timestamp=timestamp)
        return ModelResponse(parts=[part], timestamp=timestamp)

    @classmethod
    def _require_pending_key(cls, key: object) -> str:
        if isinstance(key, str):
            kind, separator, suffix = key.partition(":")
            if separator and suffix and (
                kind == "tool_result"
                or kind == "part" and suffix.isascii() and suffix.isdigit()
                and (suffix == "0" or not suffix.startswith("0"))
            ):
                return key
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "transcript_history", "reason": "pending_part_key_missing"},
        )

    @classmethod
    def _completed_parts(cls, message: ModelMessage) -> dict[str, object]:
        if isinstance(message, ModelResponse):
            return {f"part:{index}": part for index, part in enumerate(message.parts)}
        result: dict[str, object] = {}
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                key = f"tool_result:{part.tool_call_id}"
                if key in result:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "duplicate_completed_part_key"},
                    )
                result[key] = part
        return result

    async def prepare_observation(
        self,
        owner_id: str,
        messages: Sequence[ModelMessage],
        *,
        first_message_index: int,
        pending: ModelMessage | None,
        pending_keys: tuple[str, ...],
        archive: PreparedArchive | None = None,
        native_alias: tuple[NativeMessageRoot, Sequence[ModelMessage]] | None = None,
        partial_native_alias: bool = False,
    ) -> PreparedTranscriptObservation:
        require_no_run_history_lock("TranscriptRepository.prepare_observation")
        async def capture(transaction: StateTransaction):
            record = await transaction.get_record(self.head_key(owner_id))
            return await self.capture_observation(
                transaction, owner_id, messages, first_message_index=first_message_index,
                pending=pending, pending_keys=pending_keys, archive=archive, head_record=record,
                **({} if native_alias is None else {
                    "native_alias": native_alias, "partial_native_alias": partial_native_alias,
                }),
            )

        prepare = await self._store.read(capture)
        return await prepare()

    async def capture_observation(
        self, transaction: StateTransaction, owner_id: str, messages: Sequence[ModelMessage], *,
        first_message_index: int, pending: ModelMessage | None, pending_keys: tuple[str, ...],
        archive: PreparedArchive | None, head_record: StoredRecord | None,
        native_alias: tuple[NativeMessageRoot, Sequence[ModelMessage]] | None = None,
        partial_native_alias: bool = False,
    ) -> Callable[[], Awaitable[PreparedTranscriptObservation]]:
        """Capture pending facts before preparing bytes outside the source scope."""
        scope = active_state_scope()
        committed_read = scope is None or not scope.writable
        head = self.empty_head(owner_id) if head_record is None else self.decode_head(head_record)
        base_storage_revision = -1 if head_record is None else head_record.storage_revision
        cache = self._pending_cache.get(owner_id)
        cached = ()
        if (cache is not None and cache.message_index == head.message_count
                and cache.storage_revision <= base_storage_revision and cache.pending == head.pending
                and len(cache.parts) <= head.pending_part_count):
            cached = cache.parts
        previous_chunks, previous_keys = await self._capture_pending_suffix(
            transaction, head, tuple(part.key for part in cached),
        )
        prepared_archive = PreparedArchive() if archive is None else archive

        async def prepare() -> PreparedTranscriptObservation:
            if head.message_count != first_message_index:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            loaded = list(cached)
            for key, chunk in zip(previous_keys, previous_chunks, strict=True):
                values = await self._decode_chunk_messages(chunk)
                if len(values) != 1 or len(values[0].parts) != 1:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "pending_part_archive_shape_mismatch"},
                    )
                loaded.append(_PendingPart.from_message(key, values[0], chunk))
            previous = tuple(loaded)
            values = tuple(messages)
            if values and previous:
                completed_parts = self._completed_parts(values[0])
                for part in previous:
                    if part.key not in completed_parts:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "transcript_history", "reason": "pending_part_not_in_completed_message"},
                        )
                    final = self._part_message(values[0], completed_parts[part.key])
                    if not part.matches(final):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "transcript_history", "reason": "completed_pending_part_content_mismatch"},
                        )
                previous = ()
            if pending is None:
                if pending_keys or previous:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "absent_pending_message_has_keys"},
                    )
            else:
                for key in pending_keys:
                    self._require_pending_key(key)
                if len(pending.parts) != len(pending_keys) or len(set(pending_keys)) != len(pending_keys) or not pending_keys:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "pending_part_key_count_or_uniqueness_invalid"},
                    )
            archive = prepared_archive
            alias_chunks = ()
            aliased = 0
            if native_alias is not None and values:
                source, source_messages = native_alias
                snapshot = MessageArchive().snapshot(source_messages)
                source_digest, source_size = snapshot.encoded_digest()
                end = first_message_index + len(values)
                if partial_native_alias:
                    end = min(end, source.count)
                if (end > first_message_index and source.count == len(snapshot)
                        and end <= source.count and self._native_messages is not None
                        and (pending is None or partial_native_alias)
                        and self._native_messages.can_reuse_message_root(
                            source, raw_digest=source_digest, raw_size=source_size,
                        )):
                    matching = end - first_message_index
                    digest, size = MessageArchive().snapshot(values[:matching]).encoded_digest()
                    if snapshot[first_message_index:end].encoded_digest() == (digest, size):
                        alias_chunks = (TranscriptChunk(
                            owner_id, first_message_index, matching, TranscriptOrigin.RAW, "raw",
                            digest, size, source.slice(first_message_index, end),
                        ),)
                        aliased = matching
                if not partial_native_alias and aliased != len(values):
                    raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
            chunks = (*alias_chunks, *await self.prepare_chunks(
                owner_id, values[aliased:], first_message_index=first_message_index + aliased, prepared=archive,
            ))
            target = first_message_index + len(values)
            shell = None
            next_parts: list[_PendingPart] = []
            additions: list[StoredFact] = []
            if pending is not None:
                if len(pending_keys) < len(previous):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "pending_prefix_keys_truncated"},
                    )
                shell = head.pending if previous else RuntimePayloadRef(
                    StoredPayload.inline_bytes(encode_model_messages((replace(pending, parts=[]),))),
                    self._runtime_domain,
                )
                for index, (key, part) in enumerate(zip(pending_keys, pending.parts, strict=True)):
                    if key.startswith("part:"):
                        if not isinstance(pending, ModelResponse):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "transcript_history", "reason": "output_retry_pending_message_not_response"},
                            )
                    else:
                        _, _, call_id = key.partition(":")
                        if (not isinstance(pending, ModelRequest) or not isinstance(part, ToolReturnPart)
                                or part.tool_call_id != call_id):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "transcript_history", "reason": "tool_return_pending_part_identity_mismatch"},
                            )
                    if index < len(previous):
                        existing = previous[index]
                        if existing.key != key:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "transcript_history", "reason": "pending_part_key_changed"},
                            )
                        if existing.source_part is not part:
                            candidate = self._part_message(pending, part)
                            if not existing.matches(candidate):
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "transcript_history", "reason": "pending_part_content_changed"},
                                )
                        next_parts.append(replace(existing, source_part=part))
                        continue
                    message = self._part_message(pending, part)
                    chunk = await self._make_chunk(owner_id, target, (message,), TranscriptOrigin.RAW, archive)
                    next_parts.append(_PendingPart(
                        key, part, chunk, chunk.raw_size, bytes.fromhex(chunk.raw_digest),
                    ))
                    additions.append(StoredFact(
                        self._pending_stream(owner_id, target), index + 1,
                        self._head_key(owner_id), "transcript_pending_part", None, None,
                        encode_envelope({
                            "type": "transcript_chunk", "payload": _encode_persisted_domain(chunk),
                            "pending_key": key,
                        }),
                    ))
            if committed_read:
                # Only the prefix read from durable facts is safe to reuse after rollback.
                if previous:
                    self._pending_cache[owner_id] = _PendingCache(
                        head.message_count, base_storage_revision, head.pending,
                        tuple(next_parts[:len(previous)]),
                    )
                else:
                    self._pending_cache.pop(owner_id, None)
            return PreparedTranscriptObservation(
                owner_id, first_message_index, target, chunks, base_storage_revision,
                shell, tuple(next_parts), tuple(additions), archive,
            )

        return prepare

    async def commit_observation(
        self,
        transaction: StateTransaction,
        prepared: PreparedTranscriptObservation,
    ) -> None:
        await self.publish_archive(prepared.archive)
        entry = await self.get_head_in_transaction(transaction, prepared.owner_id)
        if entry is None:
            if prepared.base_storage_revision != -1:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            await self.create_head_in_transaction(transaction, prepared.owner_id)
            entry = await self.get_head_in_transaction(transaction, prepared.owner_id)
        if entry is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "observation_transcript_head_missing"},
            )
        head, record = entry
        if (
            record.storage_revision != max(0, prepared.base_storage_revision)
            or head.message_count != prepared.base_message_count
        ):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if (
            not prepared.chunks and not prepared.new_pending_parts
            and head.pending == prepared.pending
            and head.pending_part_count == len(prepared.pending_parts)
        ):
            guarded = await transaction.guard_record(
                record.key, expected_storage_revision=record.storage_revision,
            )
            if guarded is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            return
        if prepared.chunks:
            await self._append_chunks(
                transaction, prepared.owner_id, prepared.chunks, None,
                pending_state=(prepared.pending, len(prepared.pending_parts)),
            )
        else:
            next_head = replace(head, pending=prepared.pending, pending_part_count=len(prepared.pending_parts))
            upgraded = replace(
                record,
                data=encode_envelope({"type": "transcript_head", "payload": _encode_persisted_domain(next_head)}),
                storage_revision=record.storage_revision + 1,
            )
            if not await transaction.replace_record(upgraded, expected_storage_revision=record.storage_revision):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        if prepared.new_pending_parts:
            await transaction.insert_facts(prepared.new_pending_parts)
        await self.publish_native_archive(transaction, prepared.archive, owner_written=True)

    async def verify_observation(self, prepared: PreparedTranscriptObservation) -> bool:
        head = await self.get_head(prepared.owner_id)
        if head is None or head.message_count < prepared.target_message_count:
            return False
        if head.message_count == prepared.target_message_count and prepared.pending_parts:
            if head.pending is None or head.pending_part_count < len(prepared.pending_parts):
                return False
            if head.pending != prepared.pending:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "observed_pending_descriptor_mismatch"},
                )
        for chunk in prepared.chunks:
            expected = await self._decode_chunk_messages(chunk)
            actual = tuple([value async for value in self.iter_message_range(
                prepared.owner_id, start=chunk.first_message_index,
                end=chunk.first_message_index + chunk.message_count,
            )])
            if encode_model_messages(actual) != encode_model_messages(expected):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "observed_completed_messages_mismatch"},
                )
        if prepared.pending_parts and head.message_count > prepared.target_message_count:
            messages = tuple([value async for value in self.iter_message_range(
                prepared.owner_id, start=prepared.target_message_count,
                end=prepared.target_message_count + 1,
            )])
            if len(messages) != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "observed_pending_message_count_invalid"},
                )
            completed = self._completed_parts(messages[0])
            for part in prepared.pending_parts:
                if part.key not in completed:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "observed_pending_part_missing"},
                    )
                if not part.matches(self._part_message(messages[0], completed[part.key])):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "observed_pending_part_content_mismatch"},
                    )
        elif prepared.pending_parts:
            cut = replace(head, pending_part_count=len(prepared.pending_parts))
            chunks, keys = await self._store.read(
                lambda transaction: self.capture_pending_in_transaction(transaction, cut)
            )
            if keys != tuple(part.key for part in prepared.pending_parts) or chunks != tuple(part.chunk for part in prepared.pending_parts):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "observed_pending_key_or_chunk_mismatch"},
                )
        return True

    async def prepare_chunks(
        self,
        owner_id: str,
        messages: Sequence[ModelMessage],
        *,
        first_message_index: int,
        origin: TranscriptOrigin = TranscriptOrigin.RAW,
        prepared: PreparedArchive,
    ) -> tuple[TranscriptChunk, ...]:
        require_no_run_history_lock("TranscriptRepository.prepare_chunks")
        values = tuple(messages)
        chunks: list[TranscriptChunk] = []
        current: list[ModelMessage] = []
        current_start = first_message_index
        current_size = 2
        for message in values:
            encoded = encode_model_messages((message,))
            part_size = len(encoded) - 2
            candidate_size = current_size + part_size + (1 if current else 0)
            split = (
                current
                and (
                    candidate_size > _CHUNK_TARGET
                    or len(current) >= _TRANSCRIPT_CHUNK_MAX_MESSAGES
                )
            )
            if split:
                chunks.append(
                    await self._make_chunk(owner_id, current_start, current, origin, prepared)
                )
                current_start += len(current)
                current = [message]
                current_size = part_size + 2
            else:
                current.append(message)
                current_size = candidate_size
        if current:
            chunks.append(await self._make_chunk(owner_id, current_start, current, origin, prepared))
        return tuple(chunks)

    async def _make_chunk(
        self,
        owner_id: str,
        first_message_index: int,
        messages: Sequence[ModelMessage],
        origin: TranscriptOrigin,
        prepared: PreparedArchive,
    ) -> TranscriptChunk:
        snapshot = MessageArchive().snapshot(messages)
        digest, size = snapshot.encoded_digest()
        archive = await self.content_archive(create=True)
        if self._native_messages is not None:
            native = await self._native_messages.prepare_message_content(snapshot, archive=prepared)
            prepared.native_messages[native.root] = native
            prepared.native_publishers[native.root] = self._native_messages.publish_archived_messages
            root = self._native_messages.message_root(native.root)
        else:
            root = await archive.prepare_append(archive.empty_root(), tuple(
                ("model-message", raw) for raw in snapshot.encoded_payloads()
            ), prepared)
        return TranscriptChunk(
            owner_id,
            first_message_index,
            len(messages),
            origin,
            "raw",
            digest,
            size,
            root,
        )

    async def store_payload(
        self,
        value: bytes,
        *,
        raw_size: int,
    ) -> StoredPayload:
        require_no_run_history_lock("TranscriptRepository.store_payload")
        return StoredPayload.inline_bytes(value)

    def checkpoint_record_keys(
        self,
        owner_id: str,
        chunks: Sequence[TranscriptChunk],
    ) -> tuple[bytes, ...]:
        """Identify metadata touched by a contiguous checkpoint append."""
        keys = (self._head_key(owner_id), self._projection_key(owner_id))
        # Prefetch only canonical chunks; append retains ownership/range validation.
        if any(
            not isinstance(chunk, TranscriptChunk)
            or chunk.owner_id != owner_id
            or isinstance(chunk.first_message_index, bool)
            or not isinstance(chunk.first_message_index, int)
            or chunk.first_message_index < 0
            or isinstance(chunk.message_count, bool)
            or not isinstance(chunk.message_count, int)
            or not 0 < chunk.message_count <= _TRANSCRIPT_CHUNK_MAX_MESSAGES
            for chunk in chunks
        ):
            return keys
        return (
            *keys,
            *(
                self._seek_key(owner_id, boundary)
                for chunk in chunks
                for boundary in range(
                    ((chunk.first_message_index + _TRANSCRIPT_SEEK_BLOCK - 1)
                     // _TRANSCRIPT_SEEK_BLOCK) * _TRANSCRIPT_SEEK_BLOCK,
                    chunk.first_message_index + chunk.message_count,
                    _TRANSCRIPT_SEEK_BLOCK,
                )
            ),
        )

    async def append_checkpoint(
        self,
        transaction: StateTransaction,
        owner_id: str,
        chunks: Sequence[TranscriptChunk],
        projection: ContextProjection,
        quality: HistoryQuality | None = None,
        *,
        checkpoint_fact: StoredFact | None = None,
    ) -> None:
        """Write one transcript checkpoint using its known metadata write set."""
        if checkpoint_fact is not None and (type(self) is not TranscriptRepository or not chunks):
            raise ValueError("checkpoint fact batching requires a canonical transcript append")
        if type(self) is not TranscriptRepository:
            await self.append_chunks(transaction, owner_id, chunks, quality)
            await self.store_projection(transaction, owner_id, projection)
        elif chunks:
            await self._append_chunks(
                transaction, owner_id, chunks, quality, projection=projection,
                checkpoint_fact=checkpoint_fact,
            )
        else:
            await self.store_projection(transaction, owner_id, projection)

    async def append_chunks(
        self,
        transaction: StateTransaction,
        owner_id: str,
        chunks: Sequence[TranscriptChunk],
        quality: HistoryQuality | None = None,
    ) -> None:
        await self._append_chunks(transaction, owner_id, chunks, quality)

    async def _append_chunks(
        self,
        transaction: StateTransaction,
        owner_id: str,
        chunks: Sequence[TranscriptChunk],
        quality: HistoryQuality | None,
        *,
        projection: ContextProjection | None = None,
        checkpoint_fact: StoredFact | None = None,
        pending_state: tuple[RuntimePayloadRef | None, int] | None = None,
    ) -> None:
        if not chunks:
            return
        head_entry = await self.get_head_in_transaction(transaction, owner_id)
        if head_entry is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "append_transcript_head_missing"},
            )
        base_head, head_record = head_entry
        stream = self._transcript_stream(owner_id)
        owner = self._head_key(owner_id)
        current_count = base_head.message_count
        expected = current_count
        for chunk in chunks:
            if (
                chunk.owner_id != owner_id
                or chunk.message_count <= 0
                or chunk.first_message_index != expected
            ):
                _logger.info(
                    "transcript append conflict: domain=%s owner=%s "
                    "expected_index=%s actual_index=%s",
                    self._runtime_domain.value,
                    owner_id,
                    expected,
                    chunk.first_message_index,
                )
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            expected += chunk.message_count
        next_head = replace(
            base_head,
            message_count=expected,
            chunk_count=base_head.chunk_count + len(chunks),
            quality=base_head.quality if quality is None else quality,
        )
        if pending_state is not None:
            next_head = replace(next_head, pending=pending_state[0], pending_part_count=pending_state[1])
        upgraded = replace(
            head_record,
            data=encode_envelope(
                {"type": "transcript_head", "payload": _encode_persisted_domain(next_head)}
            ),
            storage_revision=head_record.storage_revision + 1,
        )
        projection_insert = None
        if projection is None:
            if not await transaction.replace_record(
                upgraded,
                expected_storage_revision=head_record.storage_revision,
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        else:
            value = self._projection_record(owner_id, projection)
            current = await transaction.get_record(value.key)
            replacements = [RecordReplacement(upgraded, head_record.storage_revision)]
            if current is None:
                projection_insert = value
            else:
                replacements.append(RecordReplacement(
                    replace(
                        value,
                        scope_key=current.scope_key,
                        parent_key=current.parent_key,
                        storage_revision=current.storage_revision + 1,
                    ),
                    current.storage_revision,
                ))
            await transaction.replace_records(tuple(replacements))
        requests = {stream: len(chunks)}
        if checkpoint_fact is not None:
            if checkpoint_fact.stream_key == stream:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "duplicate_checkpoint_fact_for_stream"},
                )
            requests[checkpoint_fact.stream_key] = 1
        high_waters = await transaction.reserve_sequences(requests)
        final = high_waters[stream]
        sequences = tuple(range(final - len(chunks) + 1, final + 1))
        await transaction.insert_facts(
            tuple(
                StoredFact(
                    stream,
                    sequence,
                    owner,
                    "transcript_chunk",
                    None,
                    chunk.origin.value,
                    encode_envelope(
                        {
                            "type": "transcript_chunk",
                            "payload": _encode_persisted_domain(chunk),
                        }
                    ),
                )
                for sequence, chunk in zip(sequences, chunks, strict=True)
            ) + (() if checkpoint_fact is None else (
                replace(checkpoint_fact, sequence=high_waters[checkpoint_fact.stream_key]),
            ))
        )
        await self._insert_message_seek_boundaries(
            transaction,
            owner_id,
            chunks,
            sequences,
            base_head.message_count,
            projection_insert=projection_insert,
        )
        _logger.debug(
            "transcript chunks appended: domain=%s owner=%s "
            "first_index=%s message_count=%s chunks=%s",
            self._runtime_domain.value,
            owner_id,
            current_count,
            expected - current_count,
            len(chunks),
        )

    async def _insert_message_seek_boundaries(
        self,
        transaction: StateTransaction,
        owner_id: str,
        chunks: Sequence[TranscriptChunk],
        sequences: Sequence[int],
        base_message_count: int,
        *,
        projection_insert: StoredRecord | None = None,
    ) -> None:
        candidates: dict[bytes, StoredRecord] = {}
        for chunk, sequence in zip(chunks, sequences, strict=True):
            start = chunk.first_message_index
            end = start + chunk.message_count
            boundary = (
                (max(start, base_message_count) + _TRANSCRIPT_SEEK_BLOCK - 1)
                // _TRANSCRIPT_SEEK_BLOCK
            ) * _TRANSCRIPT_SEEK_BLOCK
            for block_start in range(boundary, end, _TRANSCRIPT_SEEK_BLOCK):
                seek = TranscriptSeekRecord(
                    owner_id,
                    TranscriptSeekDimension.MESSAGE,
                    block_start,
                    sequence,
                    start,
                )
                key = self._seek_key(owner_id, block_start)
                candidates[key] = StoredRecord(
                    key,
                    None,
                    self._head_key(owner_id),
                    "transcript_seek",
                    f"b:{block_start:020d}".encode("ascii"),
                    None,
                    0,
                    None,
                    0,
                    None,
                    encode_envelope(
                        {
                            "type": "transcript_seek",
                            "payload": _encode_persisted_domain(seek),
                        }
                    ),
                )
        existing = await transaction.get_records(tuple(candidates))
        fresh = tuple(
            record for key, record in candidates.items() if key not in existing
        )
        if projection_insert is not None:
            fresh += (projection_insert,)
        if fresh:
            await transaction.insert_records(fresh)

    async def prepare_model_projection(
        self, messages: Sequence[ModelMessage], prepared: PreparedArchive, *,
        baseline: ContextProjection | None = None,
        baseline_frontier: tuple[StoredRecord, ...] = (),
    ) -> ContextProjection:
        if not messages:
            return ContextProjection(())
        archive = await self.content_archive(create=True)
        snapshot = MessageArchive().snapshot(messages)
        raw_digest, raw_size = snapshot.encoded_digest()
        if self._native_messages is not None:
            previous = None
            if baseline is not None and len(baseline.items) == 1:
                block = baseline.items[0]
                if (isinstance(block, ArchivedContextBlock) and isinstance(block.root, NativeMessageRoot)
                        and self._native_messages.can_reuse_message_root(
                            block.root, raw_digest=block.raw_digest, raw_size=block.raw_size,
                        )):
                    previous = (block.root, block.raw_digest, block.raw_size)
            native = await self._native_messages.prepare_message_content(snapshot, baseline=previous, archive=prepared)
            prepared.native_messages[native.root] = native
            prepared.native_publishers[native.root] = self._native_messages.publish_archived_messages
            return ContextProjection((ArchivedContextBlock(
                self._native_messages.message_root(native.root), raw_digest, raw_size,
            ),))
        root = archive.empty_root()
        start = 0
        previous_root = None
        if baseline is not None and len(baseline.items) == 1:
            block = baseline.items[0]
            if (isinstance(block, ArchivedContextBlock) and isinstance(block.root, ArchiveRoot)
                    and block.root.scope_id == archive.scope_id
                    and block.root.content_scope == archive.content_scope):
                previous_root = block.root
                if block.root.count <= len(messages):
                    prefix_digest, prefix_size = ((raw_digest, raw_size) if block.root.count == len(snapshot)
                                                  else snapshot[:block.root.count].encoded_digest())
                    if prefix_size == block.raw_size and prefix_digest == block.raw_digest:
                        root = block.root
                        start = block.root.count
                        if baseline_frontier and start < len(messages):
                            archive.reuse_frontier(root, baseline_frontier, prepared)
        encoded = tuple(("model-message", payload) for payload in snapshot[start:].encoded_payloads())
        if previous_root is not None and not start and previous_root.count:
            root = await archive.rewrite(previous_root, encoded, prepared)
        else:
            root = await archive.prepare_append(root, encoded, prepared)
        return ContextProjection((ArchivedContextBlock(root, raw_digest, raw_size),))

    def history_stream(self, history_id: str) -> bytes:
        return stream_key(
            self._namespace,
            self._tenant_id,
            self._runtime_domain.value,
            "history_transcript",
            (history_id,),
        )

    def agent_run_stream(self, agent_run_id: str) -> bytes:
        return stream_key(
            self._namespace,
            self._tenant_id,
            self._runtime_domain.value,
            "run_transcript",
            (agent_run_id,),
        )

    def transcript_stream(self, agent_run_id: str) -> bytes:
        """Return the owner stream used by this archive's domain."""
        if self._runtime_domain is PersistenceDomain.CONVERSATION:
            return self.history_stream(agent_run_id)
        return self.agent_run_stream(agent_run_id)

    async def latest_chunk(self, owner_id: str) -> TranscriptChunk | None:
        require_no_run_history_lock("TranscriptRepository.latest_chunk")
        values = await self._store.read(
            lambda transaction: transaction.list_facts(
                FactQuery(self._transcript_stream(owner_id), latest=True)
            )
        )
        if not values:
            return None
        return self.decode_chunk(values[0])

    async def iter_messages(self, owner_id: str) -> AsyncIterator[ModelMessage]:
        require_no_run_history_lock("TranscriptRepository.iter_messages")
        async for message in self._iter_messages(owner_id):
            yield message

    async def _iter_messages(self, owner_id: str, *, raw_only: bool = False) -> AsyncIterator[ModelMessage]:
        stream = self._transcript_stream(owner_id)
        after_sequence: int | None = None
        while True:
            async def capture():
                facts = await self._store.read(lambda transaction: transaction.list_facts(FactQuery(
                    stream, after_sequence=after_sequence, limit=_TRANSCRIPT_PAGE_SIZE,
                )))
                chunks = tuple(self.decode_chunk(fact) for fact in facts)
                ranges = tuple((chunk, 0, chunk.message_count) for chunk in chunks
                               if not raw_only or chunk.origin is TranscriptOrigin.RAW)
                return facts, await self._capture_chunk_ranges(ranges)

            facts, load = await self.read_content(capture)
            if not facts:
                return
            after_sequence = facts[-1].sequence
            for messages in await load():
                for message in messages:
                    yield message

    async def iter_message_range(
        self,
        owner_id: str,
        *,
        start: int,
        end: int,
    ) -> AsyncIterator[ModelMessage]:
        require_no_run_history_lock("TranscriptRepository.iter_message_range")
        if start < 0 or end < start:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        async for message in self._iter_range(
            self._transcript_stream(owner_id),
            start=start,
            end=end,
            seek_owner_id=owner_id,
        ):
            yield message

    async def capture_raw_native_range(
        self, owner_id: str, *, start: int, end: int,
    ) -> tuple[tuple[NativeMessageRoot, tuple[ModelMessage, ...]], ...]:
        """Read immutable raw chunks and their bodies from one bounded owner snapshot."""
        require_no_run_history_lock("TranscriptRepository.capture_raw_native_range")
        if not 0 <= start <= end:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "raw_native_range_invalid"},
            )
        if start == end:
            return ()

        async def capture():
            async def read(transaction):
                facts = await self._read_range_start(transaction, owner_id, start=start, end=end)
                ranges = []
                cursor = start
                while facts:
                    for chunk, left, right in self._chunk_ranges(facts, start, end):
                        if (chunk.owner_id != owner_id or chunk.origin is not TranscriptOrigin.RAW
                                or not isinstance(chunk.content, NativeMessageRoot)
                                or chunk.first_message_index + left != cursor):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "transcript_history", "reason": "raw_native_range_chunk_mismatch"},
                            )
                        ranges.append((chunk, left, right))
                        cursor += right - left
                        if cursor == end:
                            return tuple(ranges)
                    if len(facts) < _TRANSCRIPT_PAGE_SIZE:
                        break
                    facts = tuple(await transaction.list_facts(FactQuery(
                        self._transcript_stream(owner_id),
                        after_sequence=facts[-1].sequence, limit=_TRANSCRIPT_PAGE_SIZE,
                    )))
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "raw_native_range_incomplete"},
                )

            ranges = await self._store.read(read)
            return ranges, await self._capture_chunk_ranges(ranges)

        ranges, load = await self.read_content(capture)
        return tuple((chunk.content.slice(left, right), messages)
                     for (chunk, left, right), messages in zip(ranges, await load(), strict=True))

    async def iter_raw_messages(self, owner_id: str) -> AsyncIterator[ModelMessage]:
        require_no_run_history_lock("TranscriptRepository.iter_raw_messages")
        async for message in self._iter_messages(owner_id, raw_only=True):
            yield message

    async def _read_message_roots(
        self, roots: Sequence[ArchiveRoot | NativeMessageRoot], *,
        append_frontiers: dict[ArchiveRoot, tuple[StoredRecord, ...]] | None = None,
    ) -> tuple[tuple[bytes, ...], ...]:
        load = await self.read_content(lambda: self._capture_message_roots(
            roots, append_frontiers=append_frontiers,
        ))
        return await load()

    async def _capture_message_roots(
        self, roots: Sequence[ArchiveRoot | NativeMessageRoot], *,
        append_frontiers: dict[ArchiveRoot, tuple[StoredRecord, ...]] | None = None,
    ) -> Callable[[], Awaitable[tuple[tuple[bytes, ...], ...]]]:
        roots = tuple(roots)
        if not roots:
            return _empty_message_groups
        archive = await self.content_archive()
        native = tuple(root for root in roots if isinstance(root, NativeMessageRoot))
        generic = tuple(root for root in roots if isinstance(root, ArchiveRoot))
        if len(native) + len(generic) != len(roots):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if native and self._native_messages is None:
            from ._step_store import SqlStepStore

            reader = SqlStepStore.for_state_store(self._store, namespace=self._namespace, tenant_id=self._tenant_id)
            if reader is None:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            reader.bind_message_archive(archive)
            self._native_messages = reader
        native_load = await self._native_messages.capture_message_roots(native) if native else None
        generic_load = await archive.capture_ranges(generic, codec="model-message",
            append_frontiers=append_frontiers) if generic else None

        async def load() -> tuple[tuple[bytes, ...], ...]:
            native_values = iter(await native_load() if native_load is not None else ())
            generic_values = iter(await generic_load() if generic_load is not None else ())
            return tuple(next(native_values) if isinstance(root, NativeMessageRoot)
                         else next(generic_values) for root in roots)

        return load

    async def _decode_chunk_messages(self, chunk: TranscriptChunk) -> tuple[ModelMessage, ...]:
        return (await self._decode_chunks_messages((chunk,)))[0]

    async def _decode_chunks_messages(self, chunks: Sequence[TranscriptChunk]) -> tuple[tuple[ModelMessage, ...], ...]:
        return await self._decode_chunk_ranges(tuple((chunk, 0, chunk.message_count) for chunk in chunks))

    async def _decode_chunk_ranges(
        self, ranges: Sequence[tuple[TranscriptChunk, int, int]],
    ) -> tuple[tuple[ModelMessage, ...], ...]:
        load = await self.read_content(lambda: self._capture_chunk_ranges(ranges))
        return await load()

    async def _capture_chunk_ranges(
        self, ranges: Sequence[tuple[TranscriptChunk, int, int]],
    ) -> Callable[[], Awaitable[tuple[tuple[ModelMessage, ...], ...]]]:
        ranges = tuple(ranges)
        roots = []
        for chunk, start, end in ranges:
            if chunk.content.count != chunk.message_count:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "archived_chunk_message_count_mismatch"},
                )
            roots.append(chunk.content.slice(start, end))
        load_roots = await self._capture_message_roots(tuple(roots))

        async def load() -> tuple[tuple[ModelMessage, ...], ...]:
            raw_groups = await load_roots()
            results = []
            for (chunk, start, end), group in zip(ranges, raw_groups, strict=True):
                whole_chunk = start == 0 and end == chunk.message_count
                if whole_chunk:
                    raw, messages = decode_model_message_payloads(group)
                else:
                    decoded = tuple(decode_model_messages(value) for value in group)
                    if any(len(values) != 1 for values in decoded):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "transcript_history", "reason": "archived_message_slot_cardinality_invalid"},
                        )
                    messages = tuple(values[0] for values in decoded)
                if len(messages) != end - start:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "archived_message_range_count_mismatch"},
                    )
                if whole_chunk:
                    decode_payload_bytes(raw, codec=chunk.codec, raw_digest=chunk.raw_digest, raw_size=chunk.raw_size)
                results.append(messages)
            return tuple(results)

        return load

    async def load_messages(self, owner_id: str) -> tuple[ModelMessage, ...]:
        require_no_run_history_lock("TranscriptRepository.load_messages")

        async def capture():
            stream = self._transcript_stream(owner_id)
            after_sequence: int | None = None
            pages = []
            while True:
                facts = await self._store.read(
                    lambda transaction: transaction.list_facts(
                        FactQuery(stream, after_sequence=after_sequence, limit=_TRANSCRIPT_PAGE_SIZE)
                    )
                )
                if not facts:
                    return pages
                after_sequence = facts[-1].sequence
                chunks = tuple(self.decode_chunk(fact) for fact in facts)
                pages.append(await self._capture_chunk_ranges(tuple(
                    (chunk, 0, chunk.message_count) for chunk in chunks
                )))

        pages = await self.read_content(capture)
        messages = []
        for load in pages:
            for group in await load():
                messages.extend(group)
        return tuple(messages)

    async def validate_integrity(self) -> None:
        require_no_run_history_lock("TranscriptRepository.validate_integrity")
        after_sort: bytes | None = None
        after_key: bytes | None = None
        while True:
            page = await self._store.read(
                lambda transaction, sort_key=after_sort, key=after_key: transaction.list_records(
                    RecordQuery(
                        kind="transcript_head",
                        after_sort_key=sort_key,
                        after_key=key,
                        limit=_TRANSCRIPT_PAGE_SIZE,
                    )
                )
            )
            if not page:
                break
            for record in page:
                await self._validate_head_record(record)
            last = page[-1]
            after_sort = last.sort_key
            after_key = last.key
        facts = await self._store.read(lambda transaction: transaction.scan_facts())
        for fact in facts:
            if fact.kind != "transcript_pending_part":
                continue
            chunk = self.decode_chunk(fact)
            messages = await self._decode_chunk_messages(chunk)
            if (
                len(messages) != 1 or len(messages[0].parts) != 1
                or _exact_message_signature(messages[0]) != _exact_message_signature(
                    self._part_message(messages[0], messages[0].parts[0])
                )
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "pending_part_archive_signature_mismatch"},
                )

    async def _validate_head_record(self, record: StoredRecord) -> None:
        head = self._decode_head(record)
        expected_message_index = 0
        expected_chunks = 0
        after_sequence: int | None = None
        while True:
            facts = await self._store.read(
                lambda transaction, sequence=after_sequence: transaction.list_facts(
                    FactQuery(
                        self._transcript_stream(head.owner_id),
                        after_sequence=sequence,
                        limit=_TRANSCRIPT_PAGE_SIZE,
                    )
                )
            )
            if not facts:
                break
            after_sequence = facts[-1].sequence
            for fact in facts:
                if (
                    fact.kind != "transcript_chunk"
                    or fact.owner_key != record.key
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "transcript_chunk_fact_kind_or_owner_mismatch"},
                    )
                chunk = self.decode_chunk(fact)
                if (
                    chunk.owner_id != head.owner_id
                    or chunk.first_message_index != expected_message_index
                    or chunk.message_count <= 0
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "transcript_chunk_owner_or_bounds_invalid"},
                    )
                messages = await self._decode_chunk_messages(chunk)
                if len(messages) != chunk.message_count:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "transcript_chunk_decoded_count_mismatch"},
                    )
                expected_message_index += chunk.message_count
                expected_chunks += 1
        if (
            expected_message_index != head.message_count
            or expected_chunks != head.chunk_count
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_head_message_or_chunk_count_mismatch"},
            )
        if head.pending is not None:
            await self.load_pending(head)
        current = await self._store.read(
            lambda transaction: transaction.get_record(record.key)
        )
        if current is None or current.storage_revision != record.storage_revision:
            raise AIError(ErrorCode.STORAGE_CONFLICT)

    async def history_message_count(self, history_id: str, *, tenant_id: str) -> int:
        require_no_run_history_lock("TranscriptRepository.history_message_count")
        if self._history_repository is None:
            return 0
        if (
            type(self._history_repository) is ConversationHistoryRepositoryImpl
            and self._history_repository.state_store is self._store
            and tenant_id == self._tenant_id
            and self._history_repository.namespace == self._namespace
            and self._history_repository.tenant_id == self._tenant_id
            and self._runtime_domain is PersistenceDomain.CONVERSATION
        ):
            captured = await self._store.read(
                lambda transaction: self._history_repository.get_with_head_in_transaction(
                    transaction, history_id, tenant_id=tenant_id,
                )
            )
            if captured is None:
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
            record, head = captured
            head = self._validate_observed_head(history_id, head)
        else:
            record = await self._history_repository.get(history_id, tenant_id=tenant_id)
            if record is None:
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
            if record.inherited_message_count < 0:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "inherited_message_count_negative"},
                )
            head = await self.get_head(history_id)
            if head is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "missing_history_transcript_head"},
                )
        if record.inherited_message_count < 0:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "stored_inherited_message_count_negative"},
            )
        return record.inherited_message_count + head.message_count

    async def inherited_message_count(self, history_id: str, *, tenant_id: str) -> int:
        if self._history_repository is None:
            raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        record = await self._history_repository.get(history_id, tenant_id=tenant_id)
        if record is None:
            raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        return record.inherited_message_count

    async def transcript_message_count(self, owner_id: str) -> int:
        require_no_run_history_lock("TranscriptRepository.transcript_message_count")
        head = await self.get_head(owner_id)
        if head is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "missing_message_count_transcript_head"},
            )
        return head.message_count

    async def load_session_model_context(
        self,
        history_id: str,
        *,
        tenant_id: str,
    ) -> LoadedModelContext:
        require_no_run_history_lock("TranscriptRepository.load_session_model_context")

        async def capture_context():
            capture = await self.capture_session_context_metadata(history_id, tenant_id=tenant_id)
            if capture is None:
                projection, head = await self._load_context_metadata(history_id)
                history = None
            else:
                projection, history, head = capture
            if projection is not None:
                return await self.capture_projected_contexts(history_id, (projection,))
            if head is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "context_transcript_head_missing"},
                )
            if capture is None and self._history_repository is not None:
                history = await self._history_repository.get(
                    history_id, tenant_id=tenant_id,
                )
            if history is None:
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
            if head.message_count or history.inherited_message_count:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "empty_context_cursor_with_history"},
                )
            return await self.capture_projected_contexts(history_id, (ContextProjection(()),))

        load = await self.read_content(capture_context)
        return (await load())[0]

    async def capture_session_context_metadata(
        self, history_id: str, *, tenant_id: str,
    ) -> tuple[
        ContextProjection | None,
        ConversationHistoryRecord | None,
        TranscriptHeadRecord | None,
    ] | None:
        """Capture the branch, transcript boundary and mutable context selection once."""
        require_no_run_history_lock("TranscriptRepository.capture_session_context_metadata")
        repository = self._history_repository
        if repository is None or tenant_id != self._tenant_id or not self.accepts_history_capture(repository):
            return None
        history_key, head_key = repository.history_record_keys(history_id)
        projection_key = self._projection_key(history_id)
        records = await self._store.read(
            lambda transaction: transaction.get_records((history_key, head_key, projection_key))
        )
        stored_projection = records.get(projection_key)
        projection = (None if stored_projection is None else
                      _decode_enveloped_domain(stored_projection.data, ContextProjection))
        stored_head = records.get(head_key)
        head = None if stored_head is None else self._decode_head(stored_head)
        stored_history = records.get(history_key)
        history = (None if stored_history is None else
                   _decode_enveloped_domain(stored_history.data, ConversationHistoryRecord))
        if history is not None:
            if history.history_id != history_id or history.inherited_message_count < 0:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "context_metadata_history_identity_or_count_mismatch"},
                )
        if head is not None:
            head = self._validate_observed_head(history_id, head)
        return projection, history, head

    async def load_session_raw_model_context(
        self,
        history_id: str,
        *,
        tenant_id: str,
        message_count: int,
        observed_history: tuple[ConversationHistoryRecord, TranscriptHeadRecord] | None = None,
    ) -> LoadedModelContext:
        require_no_run_history_lock(
            "TranscriptRepository.load_session_raw_model_context"
        )
        if (
            isinstance(message_count, bool)
            or not isinstance(message_count, int)
            or message_count < 0
        ):
            raise ValueError("session message count must be a non-negative integer")
        history_capture = None
        if observed_history is not None:
            if self._history_repository is None or not self.accepts_history_capture(self._history_repository):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            history_capture = (self._history_repository, *observed_history)
        async def resolve():
            return await self._history_message_segments(
                history_id, tenant_id=tenant_id, start=0, end=message_count,
                history_capture=history_capture,
            )

        separate_history = (self._history_repository is not None
                            and self._history_repository.state_store.storage_group is not self._store.storage_group)
        resolution = await resolve() if separate_history else None

        async def capture():
            selected = resolution if resolution is not None else await resolve()
            segments = []
            for segment in selected.segments:
                loaders = []
                start = segment.start
                if segment.initial_load is not None:
                    loaders.append(segment.initial_load)
                    if segment.initial_facts:
                        last = self.decode_chunk(segment.initial_facts[-1])
                        start = min(segment.end, last.first_message_index + last.message_count)
                if start < segment.end:
                    loaders.append(await self.capture_message_spans(
                        segment.history_id, ((start, segment.end),), observed_head=segment.observed_head,
                    ))
                segments.append((segment, loaders))
            return segments

        segments = await self.read_content(capture)
        values: list[LoadedContextMessage] = []
        for segment, loaders in segments:
            index = segment.start
            for load in loaders:
                for messages in await load():
                    for message in messages:
                        values.append(LoadedContextMessage(message, TranscriptMessageRef(
                            PersistenceDomain.CONVERSATION, segment.history_id, index,
                        )))
                        index += 1
            if index != segment.end:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "raw_session_segment_incomplete"},
                )
        if len(values) != message_count:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "raw_session_message_count_mismatch"},
            )
        return LoadedModelContext(tuple(values))

    async def iter_session_messages(
        self,
        history_id: str,
        *,
        tenant_id: str,
    ) -> AsyncIterator[ModelMessage]:
        require_no_run_history_lock("TranscriptRepository.iter_session_messages")
        if self._runtime_domain is not PersistenceDomain.CONVERSATION:
            raise ValueError("session messages require the conversation archive")
        total = await self.history_message_count(
            history_id,
            tenant_id=tenant_id,
        )
        async for message in self.iter_session_message_range(
            history_id,
            tenant_id=tenant_id,
            start=0,
            end=total,
        ):
            yield message

    async def iter_session_message_range(
        self,
        history_id: str,
        *,
        tenant_id: str,
        start: int,
        end: int,
        history_capture: tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord] | None = None,
    ) -> AsyncIterator[ModelMessage]:
        require_no_run_history_lock(
            "TranscriptRepository.iter_session_message_range"
        )
        if start < 0 or end < start:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        resolution = await self._history_message_segments(
            history_id,
            tenant_id=tenant_id,
            start=start,
            end=end,
            history_capture=history_capture,
        )
        expected = end - start
        emitted = 0
        for segment in resolution.segments:
            async for message in self._iter_range(
                self.history_stream(segment.history_id),
                start=segment.start,
                end=segment.end,
                seek_owner_id=segment.history_id,
                observed_head=segment.observed_head,
                initial_facts=segment.initial_facts,
                initial_load=segment.initial_load,
            ):
                emitted += 1
                yield message
        if emitted != expected:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "session_message_range_incomplete"},
            )

    async def store_projection(
        self,
        transaction: StateTransaction,
        agent_run_id: str,
        projection: ContextProjection,
    ) -> None:
        value = self._projection_record(agent_run_id, projection)
        key = value.key
        current = await transaction.get_record(key)
        if current is None:
            await transaction.insert_record(value)
            return
        if not await transaction.replace_record(
            replace(
                value,
                scope_key=current.scope_key,
                parent_key=current.parent_key,
                storage_revision=current.storage_revision + 1,
            ),
            expected_storage_revision=current.storage_revision,
        ):
            raise AIError(ErrorCode.STORAGE_CONFLICT)

    def _projection_record(
        self,
        agent_run_id: str,
        projection: ContextProjection,
    ) -> StoredRecord:
        key = self._projection_key(agent_run_id)
        return StoredRecord(
            key,
            None,
            self._owner_key(agent_run_id),
            "context_projection",
            agent_run_id.encode("ascii"),
            None,
            0,
            None,
            0,
            None,
            encode_envelope(
                {
                    "type": "context_projection",
                    "payload": _encode_persisted_domain(projection),
                }
            ),
        )

    async def load_projection(self, owner_id: str) -> ContextProjection | None:
        require_no_run_history_lock("TranscriptRepository.load_projection")
        value = await self._store.read(
            lambda transaction: transaction.get_record(self._projection_key(owner_id))
        )
        if value is None:
            return None
        return _decode_enveloped_domain(value.data, ContextProjection)

    async def load_projected_context(
        self,
        owner_id: str,
        projection: ContextProjection,
    ) -> LoadedModelContext:
        return (await self.load_projected_contexts(owner_id, (projection,)))[0]

    async def load_projected_contexts(
        self,
        owner_id: str,
        projections: Sequence[ContextProjection],
    ) -> tuple[LoadedModelContext, ...]:
        if all(not projection.items for projection in projections):
            load = await self.capture_projected_contexts(owner_id, projections)
        else:
            load = await self.read_content(lambda: self.capture_projected_contexts(owner_id, projections))
        return await load()

    async def capture_projected_contexts(
        self,
        owner_id: str,
        projections: Sequence[ContextProjection],
    ) -> Callable[[], Awaitable[tuple[LoadedModelContext, ...]]]:
        """Resolve several projections with one grouped transcript read."""
        del owner_id
        require_no_run_history_lock("TranscriptRepository.load_projected_contexts")
        projection_items: list[list[tuple[object, tuple[TranscriptMessageRef, ...]]]] = []
        refs: list[TranscriptMessageRef] = []
        archive_blocks: list[ArchivedContextBlock] = []
        payloads: dict[str, StoredPayload] = {}
        for projection in projections:
            items: list[tuple[object, tuple[TranscriptMessageRef, ...]]] = []
            for item in projection.items:
                if isinstance(item, TranscriptSpanRef):
                    item_refs = tuple(
                        TranscriptMessageRef(
                            item.source_domain,
                            item.owner_id,
                            index,
                        )
                        for index in range(item.start, item.end)
                    )
                    refs.extend(item_refs)
                    items.append((item, item_refs))
                elif isinstance(item, ArchivedContextBlock):
                    archive_blocks.append(item)
                    items.append((item, ()))
                else:
                    payloads[item.content.payload.digest] = item.content.payload
                    items.append((item, ()))
            projection_items.append(items)
        load_refs = await self._capture_transcript_message_refs(tuple(refs))
        append_frontiers: dict[ArchiveRoot, tuple[StoredRecord, ...]] = {}
        load_archived = await self._capture_message_roots(tuple(block.root for block in archive_blocks),
                                                        append_frontiers=append_frontiers)

        async def load() -> tuple[LoadedModelContext, ...]:
            resolved = await load_refs()
            loaded_payloads = {
                digest: decode_model_messages(await self._read_payload(payload))
                for digest, payload in payloads.items()
            }
            archived_messages: dict[ArchiveRoot, tuple[ModelMessage, ...]] = {}
            archived_payloads: dict[ArchiveRoot, tuple[bytes, ...]] = {}
            if archive_blocks:
                groups = await load_archived()
                for block, group in zip(archive_blocks, groups, strict=True):
                    raw, messages = decode_model_message_payloads(group)
                    if len(messages) != block.root.count or len(raw) != block.raw_size:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "transcript_history", "reason": "retained_block_size_or_count_mismatch"},
                        )
                    archived_messages[block.root] = messages
                    archived_payloads[block.root] = tuple(group)
            resolved_index = 0
            results: list[LoadedModelContext] = []
            for items in projection_items:
                values: list[LoadedContextMessage] = []
                for item, item_refs in items:
                    if isinstance(item, TranscriptSpanRef):
                        values.extend(
                            resolved[resolved_index : resolved_index + len(item_refs)]
                        )
                        resolved_index += len(item_refs)
                        continue
                    messages = (archived_messages[item.root] if isinstance(item, ArchivedContextBlock)
                                else loaded_payloads[item.content.payload.digest])  # type: ignore[union-attr]
                    values.extend(
                        LoadedContextMessage(message, None) for message in messages
                    )
                root = None
                digest = None
                if items and all(isinstance(item, ArchivedContextBlock) for item, _refs in items):
                    first = items[0][0]
                    if len(items) == 1:
                        root, digest = first.root, first.raw_digest
                    elif all(type(item.root) is type(first.root) for item, _refs in items):
                        if isinstance(first.root, NativeMessageRoot):
                            if any(not isinstance(item.root, NativeMessageRoot)
                                   or (item.root.group_id, item.root.store_key) != (first.root.group_id, first.root.store_key)
                                   for item, _refs in items):
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "transcript_history", "reason": "native_content_batch_owner_mismatch"},
                                )
                            root = NativeMessageRoot(first.root.group_id, first.root.store_key,
                                tuple(span for item, _refs in items for span in item.root.slices))
                        else:
                            if any(not isinstance(item.root, ArchiveRoot)
                                   or (item.root.scope_id, item.root.content_scope) != (first.root.scope_id, first.root.content_scope)
                                   for item, _refs in items):
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={"phase": "transcript_history", "reason": "archive_content_batch_owner_mismatch"},
                                )
                            root = ArchiveRoot(first.root.scope_id, first.root.content_scope,
                                tuple(span for item, _refs in items for span in item.root.slices))
                        raw = combine_model_message_payloads(body for item, _refs in items for body in archived_payloads[item.root])
                        digest = hashlib.sha256(raw).hexdigest()
                frontier = append_frontiers.get(root, ()) if len(items) == 1 else ()
                results.append(LoadedModelContext(tuple(values), root, digest, frontier))
            return tuple(results)

        return load

    async def resolve_transcript_message_refs(
        self,
        refs: Sequence[TranscriptMessageRef],
    ) -> tuple[LoadedContextMessage, ...]:
        if not refs:
            return ()
        load = await self.read_content(lambda: self._capture_transcript_message_refs(refs))
        return await load()

    async def _capture_transcript_message_refs(
        self,
        refs: Sequence[TranscriptMessageRef],
    ) -> Callable[[], Awaitable[tuple[LoadedContextMessage, ...]]]:
        """Resolve canonical raw transcript references in caller order."""
        require_no_run_history_lock(
            "TranscriptRepository.resolve_transcript_message_refs"
        )
        if not refs:
            return _empty_message_groups
        grouped: dict[
            tuple[TranscriptRepository, str],
            list[int],
        ] = {}
        ordered_sources: list[tuple[TranscriptRepository, TranscriptMessageRef]] = []
        for ref in refs:
            source = self if ref.source_domain is self._runtime_domain else (
                self._context_sources.get(ref.source_domain)
            )
            if source is None:
                raise AIError(
                    ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                    safe_details={"phase": "transcript_repository", "reason": "context_reference_source_not_registered"},
                )
            ordered_sources.append((source, ref))
            grouped.setdefault((source, ref.owner_id), []).append(ref.message_index)
        captures = []
        for (source, owner_id), indexes in grouped.items():
            unique = sorted(set(indexes))
            windows: list[tuple[int, int]] = []
            window_start = unique[0]
            window_end = window_start + 1
            for index in unique[1:]:
                if index == window_end:
                    window_end += 1
                else:
                    windows.append((window_start, window_end))
                    window_start = index
                    window_end = index + 1
            windows.append((window_start, window_end))
            if source._store.storage_group is self._store.storage_group:
                load = await source.capture_message_spans(owner_id, windows)
            else:
                # Independent resources cannot share a transaction. Their own
                # owner and native rows are captured together when hydrated.
                async def load(source=source, owner_id=owner_id, windows=tuple(windows)):
                    return await source.load_message_spans(owner_id, windows)
            captures.append((source, owner_id, tuple(windows), load))

        async def load() -> tuple[LoadedContextMessage, ...]:
            resolved: dict[tuple[TranscriptRepository, str], dict[int, ModelMessage]] = {}
            for source, owner_id, windows, load_spans in captures:
                loaded = await load_spans()
                mapping = {}
                for (start, end), messages in zip(windows, loaded, strict=True):
                    if len(messages) != end - start:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "transcript_history", "reason": "requested_block_range_count_mismatch"},
                        )
                    mapping.update((start + offset, message) for offset, message in enumerate(messages))
                resolved[(source, owner_id)] = mapping
            result: list[LoadedContextMessage] = []
            for source, ref in ordered_sources:
                try:
                    message = resolved[(source, ref.owner_id)][ref.message_index]
                except KeyError as error:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "requested_block_slot_missing"},
                    ) from error
                result.append(LoadedContextMessage(message, ref))
            return tuple(result)

        return load

    async def load_model_context(
        self,
        owner_id: str,
    ) -> LoadedModelContext:
        require_no_run_history_lock("TranscriptRepository.load_model_context")

        async def capture():
            projection, head = await self._load_context_metadata(owner_id)
            if projection is None:
                if head is None or head.message_count:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "empty_capture_transcript_head_invalid"},
                    )
                projection = ContextProjection(())
            return await self.capture_projected_contexts(owner_id, (projection,))

        load = await self.read_content(capture)
        return (await load())[0]

    async def _load_context_metadata(
        self, owner_id: str,
    ) -> tuple[ContextProjection | None, TranscriptHeadRecord | None]:
        projection_key = self._projection_key(owner_id)
        head_key = self._head_key(owner_id)
        records = await self._store.read(
            lambda transaction: transaction.get_records((projection_key, head_key))
        )
        projection = records.get(projection_key)
        if projection is not None:
            return _decode_enveloped_domain(projection.data, ContextProjection), None
        head = records.get(head_key)
        return None, None if head is None else self._decode_head(head)

    async def _load_model_context_from_projection(
        self,
        owner_id: str,
        projection: ContextProjection,
    ) -> LoadedModelContext:
        return (await self.load_projected_contexts(owner_id, (projection,)))[0]

    async def load_message_span(
        self,
        owner_id: str,
        start: int,
        end: int,
        *,
        observed_head: TranscriptHeadRecord | None = None,
    ) -> tuple[ModelMessage, ...]:
        return (
            await self.load_message_spans(
                owner_id,
                ((start, end),),
                observed_head=observed_head,
            )
        )[0]

    async def load_message_spans(
        self,
        owner_id: str,
        windows: Sequence[tuple[int, int]],
        *,
        observed_head: TranscriptHeadRecord | None = None,
    ) -> tuple[tuple[ModelMessage, ...], ...]:
        if not windows:
            return ()
        load = await self.read_content(lambda: self.capture_message_spans(
            owner_id, windows, observed_head=observed_head,
        ))
        return await load()

    async def capture_message_spans(
        self,
        owner_id: str,
        windows: Sequence[tuple[int, int]],
        *,
        observed_head: TranscriptHeadRecord | None = None,
    ) -> Callable[[], Awaitable[tuple[tuple[ModelMessage, ...], ...]]]:
        require_no_run_history_lock("TranscriptRepository.load_message_spans")
        windows = tuple(windows)
        if not windows:
            return _empty_message_groups
        if any(start < 0 or end < start for start, end in windows):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        stop_at = max(end for _, end in windows)
        empty = all(start == end for start, end in windows)
        if empty and observed_head is not None:
            head = self._validate_observed_head(owner_id, observed_head)
            if stop_at > head.message_count:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "capture_span_exceeds_message_count"},
                )
            return lambda: _empty_spans(windows)
        read_from = stop_at if empty else min(start for start, end in windows if start < end)
        facts = await self._store.read(
            lambda transaction: self._read_range_start(
                transaction, owner_id, start=read_from, end=stop_at,
                observed_head=observed_head,
            )
        )
        if empty:
            return lambda: _empty_spans(windows)
        stop_at = max(end for start, end in windows if start < end)
        pages = []
        attempted_seek: int | None = None
        while True:
            if not facts:
                break
            after_sequence = facts[-1].sequence
            chunks = tuple(self.decode_chunk(fact) for fact in facts)
            requests = []
            targets = []
            for chunk in chunks:
                chunk_start = chunk.first_message_index
                chunk_end = chunk_start + chunk.message_count
                for index, (start, end) in enumerate(windows):
                    if start < end and chunk_start < end and chunk_end > start:
                        requests.append((chunk, max(start - chunk_start, 0), min(end - chunk_start, chunk.message_count)))
                        targets.append(index)
            pages.append((tuple(targets), await self._capture_chunk_ranges(requests)))
            if chunks and chunks[-1].first_message_index + chunks[-1].message_count >= stop_at:
                break
            if len(facts) < _TRANSCRIPT_PAGE_SIZE:
                break
            chunk_end = chunks[-1].first_message_index + chunks[-1].message_count
            next_start = min(start for start, end in windows if start < end and end > chunk_end)

            seek_start = None
            if next_start - chunk_end >= _TRANSCRIPT_SEEK_BLOCK and next_start != attempted_seek:
                seek_start = attempted_seek = next_start

            async def read_next(transaction: StateTransaction) -> tuple[StoredFact, ...]:
                sequence = after_sequence
                if seek_start is not None:
                    seek = await self._seek_fact_sequence(transaction, owner_id, seek_start)
                    if seek is not None:
                        sequence = max(sequence, seek)
                return tuple(await transaction.list_facts(FactQuery(
                    self._transcript_stream(owner_id),
                    after_sequence=sequence,
                    limit=_TRANSCRIPT_PAGE_SIZE,
                )))

            facts = await self._store.read(read_next)
        async def load() -> tuple[tuple[ModelMessage, ...], ...]:
            values: list[list[ModelMessage]] = [[] for _ in windows]
            for targets, load_page in pages:
                for index, messages in zip(targets, await load_page(), strict=True):
                    values[index].extend(messages)
            return self._validate_spans(windows, tuple(tuple(value) for value in values))

        return load

    async def _read_captured_tail(
        self,
        transaction: StateTransaction,
        owner_id: str,
        *,
        start: int,
        end: int,
        head: TranscriptHeadRecord | None,
    ) -> tuple[StoredFact, ...] | None:
        width = end - start
        if (head is None or head.message_count != end or not 0 < width < _TRANSCRIPT_PAGE_SIZE
                or not head.chunk_count or (start == 0 and head.chunk_count <= width)
                or not isinstance(transaction, FactReader)):
            return None

        # The append-only stream allocates one sequence per nonempty chunk;
        # at most width chunks can intersect the captured suffix. If the
        # entire captured stream fits, start at its first chunk.
        sequences = range(max(1, head.chunk_count - width + 1), head.chunk_count + 1)
        stream = self._transcript_stream(owner_id)
        facts = await transaction.get_facts(stream, sequences)
        if len(facts) != len(sequences):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "captured_tail_facts_missing"},
            )
        previous_end = None
        for sequence, fact in zip(sequences, facts, strict=True):
            chunk = self.decode_chunk(fact)
            if (fact.sequence != sequence or fact.stream_key != stream or fact.kind != "transcript_chunk"
                    or fact.owner_key != self._owner_key(owner_id) or chunk.owner_id != owner_id
                    or chunk.message_count <= 0
                    or (sequence == 1 and chunk.first_message_index != 0)
                    or (previous_end is None and chunk.first_message_index > start)
                    or (previous_end is not None and chunk.first_message_index != previous_end)):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "captured_tail_chunk_identity_or_bounds_invalid"},
                )
            previous_end = chunk.first_message_index + chunk.message_count
        if previous_end != end:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "captured_tail_end_mismatch"},
            )
        return facts

    async def _read_range_start(
        self,
        transaction: StateTransaction,
        owner_id: str,
        *,
        start: int,
        end: int,
        observed_head: TranscriptHeadRecord | None = None,
    ) -> tuple[StoredFact, ...]:
        """Materialize only the first bounded fact page inside the metadata read."""
        batch_head_and_seek = observed_head is None and 0 < start < end
        if batch_head_and_seek:
            head_key = self._head_key(owner_id)
            block = (start // _TRANSCRIPT_SEEK_BLOCK) * _TRANSCRIPT_SEEK_BLOCK
            seek_key = self._seek_key(owner_id, block)
            records = await transaction.get_records((head_key, seek_key))
            head_record = records.get(head_key)
            head = self._validate_observed_head(
                owner_id, None if head_record is None else self._decode_head(head_record),
            )
            sequence = self._seek_record_sequence(records.get(seek_key), message_index=start)
        else:
            head = await self._resolve_observed_head(transaction, owner_id, observed_head)
            sequence = None
        if end > head.message_count:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "captured_range_exceeds_message_count"},
            )
        if start == end:
            return ()
        if not batch_head_and_seek:
            sequence = await self._seek_fact_sequence(transaction, owner_id, start)
        return tuple(await transaction.list_facts(FactQuery(
            self._transcript_stream(owner_id),
            after_sequence=sequence,
            limit=_TRANSCRIPT_PAGE_SIZE,
        )))

    async def _seek_fact_sequence(
        self,
        transaction: StateTransaction,
        owner_id: str,
        message_index: int,
    ) -> int | None:
        if message_index < 0:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if message_index == 0:
            return None
        block = (message_index // _TRANSCRIPT_SEEK_BLOCK) * _TRANSCRIPT_SEEK_BLOCK
        record = await transaction.get_record(self._seek_key(owner_id, block))
        return self._seek_record_sequence(record, message_index=message_index)

    def _seek_record_sequence(self, record: StoredRecord | None, *, message_index: int) -> int | None:
        if record is None:
            return None
        block = (message_index // _TRANSCRIPT_SEEK_BLOCK) * _TRANSCRIPT_SEEK_BLOCK
        try:
            seek = _decode_enveloped_domain(record.data, TranscriptSeekRecord)
        except (AIError, TypeError, ValueError):
            return None
        if (
            record.kind != "transcript_seek"
            or seek.block_start != block
            or seek.dimension is not TranscriptSeekDimension.MESSAGE
            or seek.chunk_first_message_index > message_index
        ):
            return None
        return seek.fact_sequence - 1 if seek.fact_sequence > 0 else None

    async def _resolve_observed_head(
        self,
        transaction: StateTransaction,
        owner_id: str,
        observed_head: TranscriptHeadRecord | None,
    ) -> TranscriptHeadRecord:
        head = observed_head
        if head is None:
            entry = await self.get_head_in_transaction(transaction, owner_id)
            head = None if entry is None else entry[0]
        return self._validate_observed_head(owner_id, head)

    def _validate_observed_head(
        self,
        owner_id: str,
        head: TranscriptHeadRecord | None,
    ) -> TranscriptHeadRecord:
        if (
            head is None
            or head.owner_domain is not self._owner_domain
            or head.owner_id != owner_id
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "observed_transcript_head_missing_or_wrong_owner"},
            )
        return head

    def _validate_spans(
        self,
        windows: Sequence[tuple[int, int]],
        values: tuple[tuple[ModelMessage, ...], ...],
    ) -> tuple[tuple[ModelMessage, ...], ...]:
        if any(
            start < 0
            or end < start
            or len(value) != end - start
            for (start, end), value in zip(windows, values, strict=True)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "observed_span_bounds_or_count_invalid"},
            )
        return values


    async def _history_message_segments(
        self,
        history_id: str,
        *,
        tenant_id: str,
        start: int,
        end: int,
        history_capture: tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord] | None = None,
    ) -> _HistoryResolution:
        """Resolve only the visible transcript segments touched by a range."""
        require_no_run_history_lock(
            "TranscriptRepository._history_message_segments"
        )
        if start < 0 or end < start:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if self._history_repository is None:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "transcript_repository", "reason": "history_repository_missing"},
            )

        async def read(
            transaction: StateTransaction,
        ) -> _HistoryResolution:
            if history_capture is not None:
                owner, record, captured_head = history_capture
                if tenant_id != self._tenant_id or not self.accepts_history_capture(owner):
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                if record.history_id != history_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "requested_history_identity_mismatch"},
                    )
                transcript_head = self._validate_observed_head(history_id, captured_head)
                local_messages = transcript_head.message_count
            elif (
                type(self._history_repository) is ConversationHistoryRepositoryImpl
                and self._history_repository.namespace == self._namespace
                and self._history_repository.tenant_id == self._tenant_id
            ):
                captured = await self._history_repository.get_with_head_in_transaction(
                    transaction, history_id, tenant_id=tenant_id,
                )
                if captured is None:
                    raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
                record, captured_head = captured
                transcript_head = self._validate_observed_head(history_id, captured_head)
                local_messages = transcript_head.message_count
            else:
                # Custom adapters and subclasses retain their scalar read semantics.
                record = await self._history_repository.get_in_transaction(
                    transaction, history_id, tenant_id=tenant_id,
                )
                if record is None:
                    raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
                local_messages = await self._history_repository.local_head_in_transaction(
                    transaction, history_id,
                )
                transcript_entry = await self.get_head_in_transaction(transaction, history_id)
                if transcript_entry is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "session_range_transcript_entry_missing"},
                    )
                transcript_head, _transcript_record = transcript_entry
                if transcript_head.message_count != local_messages:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "session_range_local_count_mismatch"},
                    )
            inherited = record.inherited_message_count
            total = inherited + transcript_head.message_count
            if end > total:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "session_range_exceeds_total"},
                )
            if start == end:
                return _HistoryResolution(())
            roots = await self._history_repository.get_forest_roots_in_transaction(
                transaction,
                record.prefix_index_head_id,
                max_roots=64,
            )
            resolved = await resolve_history_range_lazy(
                roots,
                lambda node_id: self._history_repository.get_index_node_in_transaction(
                    transaction,
                    node_id,
                ),
                owner_history_id=history_id,
                local_message_count=local_messages,
                inherited_message_count=inherited,
                range_start=start,
                range_end=end,
            )
            segments = tuple(
                _HistorySegment(
                    item.segment.owner_history_id,
                    item.local_start,
                    item.local_end,
                    transcript_head if item.segment.owner_history_id == history_id else None,
                )
                for item in resolved
            )
            # Only the first segment is prefetched; later segments and pages stay lazy.
            if segments and self._store is self._history_repository.state_store:
                first = segments[0]
                facts = (None if history_capture is None else await self._read_captured_tail(
                    transaction, first.history_id, start=first.start, end=first.end,
                    head=first.observed_head,
                ))
                if facts is None:
                    facts = await self._read_range_start(
                        transaction, first.history_id, start=first.start, end=first.end,
                        observed_head=first.observed_head,
                    )
                ranges = self._chunk_ranges(facts, first.start, first.end)
                load = await self._capture_chunk_ranges(ranges)
                segments = (replace(first, initial_facts=facts, initial_load=load), *segments[1:])
            return _HistoryResolution(segments)

        try:
            source = self._history_repository.state_store
            if source.storage_group is self._store.storage_group:
                return await self.read_content(lambda: source.read(read))
            return await source.read(read)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "history_segments_decode_failed"},
            ) from error

    def _chunk_ranges(
        self, facts: Sequence[StoredFact], start: int, end: int,
    ) -> tuple[tuple[TranscriptChunk, int, int], ...]:
        chunks = tuple(self.decode_chunk(fact) for fact in facts)
        return tuple(
            (chunk, max(start - chunk.first_message_index, 0),
             min(end - chunk.first_message_index, chunk.message_count))
            for chunk in chunks
            if chunk.first_message_index < end and chunk.first_message_index + chunk.message_count > start
        )

    async def _iter_range(
        self,
        stream: bytes,
        *,
        start: int,
        end: int,
        seek_owner_id: "str | None" = None,
        observed_head: "TranscriptHeadRecord | None" = None,
        initial_facts: tuple[StoredFact, ...] | None = None,
        initial_load: Callable[[], Awaitable[tuple[tuple[ModelMessage, ...], ...]]] | None = None,
    ) -> AsyncIterator[ModelMessage]:
        expected = end - start
        emitted = 0
        facts = initial_facts
        load = initial_load
        after_sequence = None
        while True:
            if load is None:
                async def capture():
                    if after_sequence is None and seek_owner_id is not None:
                        values = await self._store.read(
                            lambda transaction: self._read_range_start(
                                transaction, seek_owner_id, start=start, end=end,
                                observed_head=observed_head,
                            )
                        )
                    else:
                        values = await self._store.read(lambda transaction: transaction.list_facts(FactQuery(
                            stream, after_sequence=after_sequence, limit=_TRANSCRIPT_PAGE_SIZE,
                        )))
                    return values, await self._capture_chunk_ranges(self._chunk_ranges(values, start, end))

                facts, load = await self.read_content(capture)
            if not facts:
                break
            after_sequence = facts[-1].sequence
            groups = await load()
            load = None
            for messages in groups:
                for message in messages:
                    emitted += 1
                    yield message
            if (any(self.decode_chunk(fact).first_message_index >= end for fact in facts)
                    or len(facts) < _TRANSCRIPT_PAGE_SIZE):
                break
        if emitted != expected:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_range_incomplete"},
            )

    async def _read_payload(self, payload: StoredPayload) -> bytes:
        require_no_run_history_lock("TranscriptRepository._read_payload")
        if payload.encoding == "json-attachments":
            async def resolve(reference: ObjectRef) -> bytes:
                if self._object_reader is not None:
                    return await self._object_reader(self._runtime_domain, reference)
                if self._object_store is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "transcript_history", "reason": "resolve_object_store_missing"},
                    )
                return await read_object(self._object_store, reference.key,
                                         expected_digest=reference.digest, expected_size=reference.size)
            return await read_attachment_payload(payload, read_object=resolve)
        if payload.kind == "inline":
            try:
                value = payload.decode()
            except (TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "transcript_payload_decode_failed"},
                ) from error
            if payload.encoding == "json":
                return canonical_json_bytes(value)
            if isinstance(value, str):
                return value.encode("utf-8")
            if not isinstance(value, bytes):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "transcript_history", "reason": "transcript_payload_not_binary"},
                )
            return value
        if payload.ref is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_payload_object_reference_missing"},
            )
        if self._object_reader is not None:
            return await self._object_reader(self._runtime_domain, payload.ref)
        if self._object_store is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_payload_object_store_missing"},
            )
        return await read_object(
            self._object_store,
            payload.ref.key,
            expected_digest=payload.digest,
            expected_size=payload.size,
        )

    async def read_payload(
        self, payload: StoredPayload, *, source_domain: PersistenceDomain | None = None,
    ) -> bytes:
        if source_domain is not None and not isinstance(source_domain, PersistenceDomain):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if payload.encoding == "json-attachments" and source_domain not in (None, self._runtime_domain):
            require_no_run_history_lock("TranscriptRepository.read_payload")
            if self._object_reader is None:
                raise AIError(
                    ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                    safe_details={"phase": "transcript_repository", "reason": "attachment_object_reader_missing"},
                )
            return await read_attachment_payload(payload, read_object=lambda ref: self._object_reader(source_domain, ref))
        if source_domain is None or source_domain is self._runtime_domain or payload.kind == "inline":
            return await self._read_payload(payload)
        require_no_run_history_lock("TranscriptRepository.read_payload")
        if self._object_reader is None or payload.ref is None:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "transcript_repository", "reason": "object_reader_or_payload_reference_missing"},
            )
        return await self._object_reader(source_domain, payload.ref)

    def decode_chunk(self, fact: StoredFact) -> TranscriptChunk:
        try:
            return _decode_enveloped_domain(fact.data, TranscriptChunk)
        except AIError:
            raise
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "transcript_history", "reason": "transcript_chunk_decode_failed"},
            ) from error

    def _owner_key(self, owner_id: str) -> bytes:
        return self._head_key(owner_id)

    def _head_key(self, owner_id: str) -> bytes:
        return record_key(
            self._namespace,
            self._tenant_id,
            self._runtime_domain.value,
            "transcript_head",
            (owner_id,),
        )

    def head_key(self, owner_id: str) -> bytes:
        """Return the physical key for one typed transcript head."""
        return self._head_key(owner_id)

    def _seek_key(self, owner_id: str, block_start: int) -> bytes:
        return record_key(
            self._namespace,
            self._tenant_id,
            self._runtime_domain.value,
            "transcript_seek",
            (owner_id, TranscriptSeekDimension.MESSAGE.value, str(block_start)),
        )

    def _transcript_stream(self, owner_id: str) -> bytes:
        return (
            self.history_stream(owner_id)
            if self._runtime_domain is PersistenceDomain.CONVERSATION
            else self.agent_run_stream(owner_id)
        )

    def _pending_stream(self, owner_id: str, message_index: int) -> bytes:
        if isinstance(message_index, bool) or not isinstance(message_index, int) or not 0 <= message_index < 1 << 63:
            raise ValueError("transcript index is outside the signed 64-bit range")
        return stream_key(
            self._namespace, self._tenant_id, self._runtime_domain.value,
            "transcript_pending_parts", (owner_id, str(message_index)),
        )

    def _projection_key(self, agent_run_id: str) -> bytes:
        return record_key(
            self._namespace,
            self._tenant_id,
            self._runtime_domain.value,
            "context_projection",
            (agent_run_id,),
        )

    def projection_key(self, agent_run_id: str) -> bytes:
        """Return the physical key for one context projection."""
        return self._projection_key(agent_run_id)


async def _empty_message_groups() -> tuple:
    return ()


async def _empty_spans(windows: Sequence[tuple[int, int]]) -> tuple[tuple[ModelMessage, ...], ...]:
    return tuple(() for _window in windows)


__all__ = ["TranscriptRepository"]
