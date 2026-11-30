#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline deletion of unreferenced Runtime-owned object candidates."""

import hashlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from ..core import JsonValue, RUNTIME_OBJECT_STORE_ID, validate_page_limit
from ..steps import native_store_locator, native_store_key
from ..errors import AIError, ErrorCode
from ..model.attachments import read_attachment_payload
from ..storage import (
    ObjectRef,
    ObjectStat,
    ObjectStore,
    ObjectStoreInspection,
    ObjectStoreDeletion,
    read_object,
)
from ._archive_closure import (
    ArchiveClosure, NativeMessageClosure, iter_archive_content_refs, iter_archive_roots,
    iter_native_message_roots, require_known_retention, validate_native_message_content,
)
from ._object_key import ObjectKeyFactory
from ._payload import decode_payload_bytes
from ._tool_operation_content import expand_tool_content, expand_native_tool_content
from ._native_tool_result import restore_native_tool_result_payload
from ._native_tool_arguments import restore_native_tool_arguments_payload
from ._native_tool_error import restore_native_tool_error_payload
from ._archive import archive_content_scope
from ._record_key import decode_key_components, RECORD_KEY_MAX_BYTES
from ._pending_operation_reference import pending_operation_values
from ._execution_content import (expand_retained_execution_content, expand_native_execution_content,
                                 restore_native_text_payload)
from ._sql import SqlStateStorageGroup, SqlStateStore
from ._step_schema import native_message_sql_tables
from ._step_maintenance import inspect_native_message_tables, native_message_partitions
from ._session_transcript import decode_session_input_reference, scan_ordinary_message_roots
from ._capability_marker import has_capability_partition_marker
from .codec import (iter_runtime_object_dependencies, iter_runtime_object_refs, decode_envelope, restore_native_user_input,
                    execution_payload_slots, tool_payload_slots, native_user_input_reference,
                    native_text_reference, native_tool_result_reference, native_tool_arguments_reference, native_tool_error_reference)
from .captures import (
    CAPTURE_RECORD_KINDS, capture_retention_value, capture_state_closure,
    capture_record_key, capture_record_scope, capture_record_value, expand_snapshot_capture, input_capture_expiry_key,
)
from ._plan import PersistenceDomain
from ._snapshot import SnapshotExclusiveGuard
from .state import (
    FactScanCursor,
    OperationScanCursor,
    RecordScanCursor,
    SqlStateRowReader,
    StateStorageGroup,
    StateStore,
    StateTransaction,
    StoredRecord,
)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


ObjectCandidate = tuple[PersistenceDomain, ObjectRef]
_MANIFEST_PREFIXES = ("v1/asset-snapshot/",)


@dataclass(frozen=True, slots=True)
class ObjectCleanupResult:
    deleted: tuple[ObjectCandidate, ...] = ()
    missing: tuple[ObjectCandidate, ...] = ()
    retained: tuple[ObjectCandidate, ...] = ()
    blocked: tuple[ObjectCandidate, ...] = ()


@dataclass(frozen=True, slots=True)
class CaptureCleanupResult:
    deleted: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    retained: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()


async def _capture_owners(partitions: Mapping[StateStore, PersistenceDomain]) -> tuple[list[tuple[StateStore, StoredRecord]], list[JsonValue]]:
    records, values = [], []
    for store in partitions:
        cursor = None
        while True:
            page = await store.read(lambda tx: tx.scan_records_page(after=cursor, limit=1000))
            for record in page:
                require_known_retention(None if record.kind == "archive_content" else
                                        capture_retention_value(record) if record.kind in CAPTURE_RECORD_KINDS
                                        else record.data, state=record.state)
                records.append((store, record))
            if len(page) < 1000:
                break
            cursor = RecordScanCursor(page[-1].kind, page[-1].key)
        cursor = None
        while True:
            page = await store.read(lambda tx: tx.scan_facts_page(after=cursor, limit=1000))
            values.extend(dict(value.data) for value in page)
            if len(page) < 1000:
                break
            cursor = FactScanCursor(page[-1].stream_key, page[-1].sequence)
        cursor = None
        while True:
            page = await store.read(lambda tx: tx.scan_operations_page(after=cursor, limit=1000))
            values.extend(dict(value.data) for value in page)
            if len(page) < 1000:
                break
            cursor = OperationScanCursor(page[-1].key)
    return records, values


def _capture_closure(records: list[tuple[StateStore, StoredRecord]], values: list[JsonValue], *,
                     namespace: str, tenant_id: str, excluded_keys: tuple[str, ...] = ()) -> frozenset[str]:
    locations = {(store, capture_record_key(record)) for store, record in records if record.kind in CAPTURE_RECORD_KINDS}
    live = {capture_record_key(record) for store, record in records if record.kind in CAPTURE_RECORD_KINDS
            and (store, input_capture_expiry_key(capture_record_key(record))) not in locations}
    markers = {capture_record_key(record) for _store, record in records
               if record.kind == "input_capture" and capture_record_key(record).startswith("v1/input-capture/expired/")}
    visible = tuple(record for _store, record in records if record.kind not in CAPTURE_RECORD_KINDS
                    or capture_record_key(record) not in markers
                    or capture_record_value(record)["capture_key"] not in live)
    # Identical logical keys may live in isolated physical sources. A marker in
    # one source cannot revoke the other source's independently retained body.
    counts = Counter(capture_record_key(record) for _store, record in records if record.kind in CAPTURE_RECORD_KINDS)
    duplicates = {key for key in live if counts[key] > 1}
    roots = (*values, *(capture_retention_value(record) for _store, record in records
                       if record.kind in CAPTURE_RECORD_KINDS and capture_record_key(record) in duplicates))
    return capture_state_closure(visible, values=roots, excluded_keys=excluded_keys,
        namespace=namespace, tenant_id=tenant_id) | markers


async def purge_unreferenced_captures(
    candidates: tuple[str, ...], *, namespace: str, tenant_id: str,
    stores: Mapping[PersistenceDomain, StateStore], exclusive: SnapshotExclusiveGuard,
    capability_stores: Mapping[str, StateStore] | None = None, limit: int = 100,
) -> CaptureCleanupResult:
    """Delete capture metadata only after its routed state owners release it."""
    validate_page_limit(limit)
    selected = tuple(dict.fromkeys(candidates))
    groups = {store.storage_group: domain for domain, store in stores.items()}
    if capability_stores or any(not isinstance(group, StateStorageGroup) for group in groups):
        return CaptureCleanupResult(blocked=selected)
    async with exclusive.offline_exclusivity():
        partitions = {store: domain for group, domain in groups.items() for store in await group.scan_stores()}
        if any([await store.read(has_capability_partition_marker) for store in partitions]):
            return CaptureCleanupResult(blocked=selected)
        records, values = await _capture_owners(partitions)
        closure = _capture_closure(records, values, excluded_keys=selected, namespace=namespace, tenant_id=tenant_id)
        captures = {capture_record_key(record): (store, record) for store, record in records
                    if record.kind in CAPTURE_RECORD_KINDS and capture_record_scope(record) == (namespace, tenant_id)}
        deleted, missing, retained, blocked = [], [], [], []
        for key in selected:
            if key in closure:
                retained.append(key)
            elif len(deleted) + len(missing) >= limit:
                blocked.append(key)
            elif key not in captures:
                missing.append(key)
            else:
                store, record = captures[key]
                removed = await store.mutate(lambda tx: tx.delete_record(record.key,
                    expected_storage_revision=record.storage_revision))
                (deleted if removed else missing).append(key)
        return CaptureCleanupResult(tuple(deleted), tuple(missing), tuple(retained), tuple(blocked))


def _is_canonical_runtime_key(key: str, domain: PersistenceDomain, digest: str) -> bool:
    """Only framed Runtime keys can be named by an ordinary attachment."""
    prefix = "v1/runtime/"
    if not key.startswith(prefix):
        return False
    remaining = key[len(prefix):]
    parts = []
    for _ in range(2):
        length, separator, rest = remaining.partition(":")
        if (not separator or not 1 <= len(length) <= 9
                or not length.isascii() or not length.isdecimal()):
            return False
        size = int(length)
        if len(rest) <= size or rest[size] != "/":
            return False
        parts.append(rest[:size])
        remaining = rest[size + 1:]
    try:
        return key == ObjectKeyFactory(parts[0]).key(domain, parts[1], digest)
    except (AIError, ValueError):
        return False


_ORDINARY_ATTACHMENT_SCAN_PAGE = 32


async def _ordinary_input_object_keys(
    store: SqlStateStore, *, namespace: str, tenant_id: str, candidates: set[str],
) -> set[str]:
    """Prove reachability for all candidates in one offline keyset sweep.

    Worst case: linear in the scoped turns, with only one projected page and
    the candidate keys in memory. Never run this against active writers.
    """
    from sqlalchemy import select

    from ..execution import StoredUserInput
    from ._session_turn_sql import SESSION_TURN_TABLE
    from .codec import decode_domain
    from .state import state_store_key

    columns = store.storage_group.metadata.tables[SESSION_TURN_TABLE].c
    scope = state_store_key(namespace, tenant_id, "regenerable-session")
    object_keys = ObjectKeyFactory(namespace)
    input_value = columns.request_json["input"]

    async def scan(transaction: StateTransaction) -> set[str]:
        if not isinstance(transaction, SqlStateRowReader):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        protected: set[str] = set()
        after = 0
        while True:
            rows = await transaction.read_sql_rows(
                store.context,
                select(
                    columns.id, columns.turn_id, input_value.label("input"),
                    columns.request_json["graph_execution"].as_string().label("graph_execution"),
                    columns.request_json["prompt"].as_string().label("prompt"),
                ).where(
                    columns.scope_key == scope, columns.id > after,
                ).order_by(columns.id).limit(_ORDINARY_ATTACHMENT_SCAN_PAGE),
            )
            for row in rows:
                if row["input"] is None or decode_session_input_reference(
                    row, row["turn_id"].decode("utf-8"),
                ) is not None:
                    continue
                admitted = decode_domain(row["input"], StoredUserInput)
                for reference in admitted.payload.object_refs():
                    if (reference.store_id != RUNTIME_OBJECT_STORE_ID
                            or reference.key != object_keys.key(PersistenceDomain.EXECUTION, tenant_id, reference.digest)):
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    if reference.key in candidates:
                        protected.add(reference.key)
            if protected == candidates or len(rows) < _ORDINARY_ATTACHMENT_SCAN_PAGE:
                return protected
            after = rows[-1]["id"]


    return await store.read(scan)


async def purge_unreferenced_objects(
    candidates: tuple[ObjectCandidate, ...], *, namespace: str, tenant_id: str,
    stores: Mapping[PersistenceDomain, StateStore],
    object_stores: Mapping[PersistenceDomain, ObjectStore],
    exclusive: SnapshotExclusiveGuard, limit: int = 100,
    archive_object_stores: Mapping[PersistenceDomain, ObjectStore] | None = None,
    capability_stores: Mapping[str, StateStore] | None = None,
) -> ObjectCleanupResult:
    """Invalidate native evidence even when offline collection cannot complete."""
    from ._step_store import SqlStepStore

    validate_page_limit(limit)
    groups = {store.storage_group for store in stores.values()}
    async with exclusive.offline_exclusivity():
        try:
            return await _purge_unreferenced_objects(
                candidates, namespace=namespace, tenant_id=tenant_id, stores=stores,
                object_stores=object_stores, exclusive=exclusive, limit=limit,
                archive_object_stores=archive_object_stores, capability_stores=capability_stores,
            )
        finally:
            # Old evidence must expire before the exclusion guard admits any
            # writer, including when its asynchronous exit yields control.
            for group in groups:
                if isinstance(group, SqlStateStorageGroup):
                    SqlStepStore.invalidate_context(group.context)


async def _retain_ordinary_bindings(group, closure: ArchiveClosure) -> None:
    """Retain the exact binding roots for all tenant partitions in this SQL group."""
    from sqlalchemy import select
    from ._archive import archive_scope_parts, decode_archive_scope
    from ._session_transcript import SESSION_TURN_TABLE
    from .state import state_store_key

    table = group.metadata.tables.get(SESSION_TURN_TABLE)
    if table is None:
        return
    scopes = {}
    for _, content_scope, identity in closure.binding_contents():
        if identity.startswith("execution-binding:"):
            owner = archive_scope_parts(decode_archive_scope(content_scope))
            scopes[state_store_key(*owner, "regenerable-session")] = content_scope
    after = 0
    async with group.context.sessions() as session:
        await group.context.dialect.begin_consistent_read(session)
        while True:
            rows = (await session.execute(select(
                table.c.id, table.c.scope_key, table.c.binding_key,
            ).where(table.c.id > after).order_by(table.c.id).limit(128))).mappings().all()
            for row in rows:
                content_scope = scopes.get(row["scope_key"])
                if content_scope is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "object_cleanup", "reason": "ordinary_content_scope_missing"},
                    )
                closure.mark_content(closure.scope_id, content_scope, "execution-binding:" + row["binding_key"].hex())
            if len(rows) < 128:
                return
            after = rows[-1]["id"]


async def _purge_unreferenced_objects(
    candidates: tuple[ObjectCandidate, ...], *, namespace: str, tenant_id: str,
    stores: Mapping[PersistenceDomain, StateStore],
    object_stores: Mapping[PersistenceDomain, ObjectStore],
    exclusive: SnapshotExclusiveGuard, limit: int = 100,
    archive_object_stores: Mapping[PersistenceDomain, ObjectStore] | None = None,
    capability_stores: Mapping[str, StateStore] | None = None,
) -> ObjectCleanupResult:
    """Delete only after the caller quiesces all users of the routed stores.

    Object keys can be shared across domain routes. A reference from any state
    record or retained object manifest therefore protects the physical key.
    Cleanup receipts are deletion work, rather than content retention roots.
    The limit bounds deletions, not scans or references retained by other owners.
    """
    archive_objects = object_stores if archive_object_stores is None else archive_object_stores

    def source_for(domain: PersistenceDomain, reference: ObjectRef) -> ObjectStore:
        return (archive_objects if reference.key.startswith("v1/archive/") else object_stores)[domain]

    validate_page_limit(limit)
    selected = tuple(dict.fromkeys(candidates))
    if any(not isinstance(store, ObjectStoreInspection) for store in (*object_stores.values(), *archive_objects.values())):
        return ObjectCleanupResult(blocked=selected)
    groups = {}
    for domain, store in stores.items():
        groups.setdefault(store.storage_group, domain)
    if any(not isinstance(group, StateStorageGroup) for group in groups):
        return ObjectCleanupResult(blocked=selected)
    if capability_stores:
        return ObjectCleanupResult(blocked=selected)
    native_closures = {}
    native_groups = {}
    archive_closures = {}
    archive_stores = {}
    partitions = {}
    for group, domain in groups.items():
        for partition in await group.scan_stores():
            partitions.setdefault(partition, domain)
    for partition in partitions:
        if await partition.read(has_capability_partition_marker):
            return ObjectCleanupResult(blocked=selected)
    for group, domain in groups.items():
        opened = await group.open_archive()
        if opened is not None:
            scope, archive = opened
            records = []
            cursor = None
            while True:
                page = await archive.read(lambda tx: tx.scan_records_page(after=cursor, limit=1000))
                records.extend(page)
                if len(page) < 1000:
                    break
                cursor = RecordScanCursor(page[-1].kind, page[-1].key)
            if scope in archive_closures:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "duplicate_archive_closure"},
                )
            archive_closures[scope] = ArchiveClosure(scope, records)
            archive_stores[scope] = archive
            if isinstance(group, SqlStateStorageGroup):
                await _retain_ordinary_bindings(group, archive_closures[scope])
    for group, domain in groups.items():
        if not isinstance(group, SqlStateStorageGroup):
            continue
        from sqlalchemy import select

        names = await inspect_native_message_tables(group.context, group.metadata)
        if not names:
            async for _ in scan_ordinary_message_roots(group):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "ordinary_message_root_route_missing"},
                )
            continue
        tables = native_message_sql_tables()
        async with group.context.sessions() as session:
            await group.context.dialect.begin_consistent_read(session)
            rows = {}
            for name in names:
                table = tables[name]
                statement = select(table)
                if name == "ai_messages":
                    # Typed Step payload bytes share this physical relation but
                    # are owned and swept by ArchiveClosure, never Native GC.
                    native_partitions = await native_message_partitions(group.context, session, table)
                    statement = statement.where(table.c.store_key.in_(native_partitions),
                        table.c.store_locator.in_(tuple(native_store_locator(key) for key in native_partitions)))
                result = await group.context.run_statement(session.execute(statement))
                rows[name] = result.mappings().all()
        snapshots = rows.get("ai_step_snapshots", ())
        sequences, messages = rows["ai_message_sequences"], rows["ai_messages"]
        closure = NativeMessageClosure(sequences)
        for snapshot in snapshots:
            closure.mark_snapshot(snapshot)
        bodies = {(row["store_key"], row["sha256"]): row for row in messages}
        opened = await group.open_archive()
        async for root in scan_ordinary_message_roots(group):
            if opened is None or root.group_id != opened[0]:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            closure.mark(root.store_key, root.slices)
        sequence_ids = {(row["store_key"], row["sha256"]) for row in sequences}
        native_groups[group] = closure, bodies, domain, None if opened is None else opened[0], sequence_ids
        if opened is not None:
            if opened[0] in native_closures:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "duplicate_native_closure"},
                )
            native_closures[opened[0]] = closure

    candidate_locations = {(id(source_for(domain, reference)), reference.key) for domain, reference in candidates}
    protected: set[str] = set()
    foreign_ordinary_candidates: set[str] = set()
    conversation = stores.get(PersistenceDomain.CONVERSATION)
    if isinstance(conversation, SqlStateStore):
        object_keys = ObjectKeyFactory(namespace)
        local_ordinary_candidates: set[str] = set()
        for domain, reference in selected:
            if (reference.store_id == RUNTIME_OBJECT_STORE_ID
                    and reference.key == object_keys.key(domain, tenant_id, reference.digest)):
                local_ordinary_candidates.add(reference.key)
            elif _is_canonical_runtime_key(reference.key, domain, reference.digest):
                # Other namespaces or tenants may borrow these same stores;
                # this scoped scan cannot prove their objects unreachable.
                foreign_ordinary_candidates.add(reference.key)
        if local_ordinary_candidates:
            protected.update(await _ordinary_input_object_keys(
                conversation, namespace=namespace, tenant_id=tenant_id, candidates=local_ordinary_candidates,
            ))

    visited: set[tuple[int, str, str, int]] = set()
    metadata: dict[tuple[int, str], ObjectStat | None] = {}

    async def read_metadata(source: ObjectStore, key: str) -> ObjectStat | None:
        location = id(source), key
        if location not in metadata:
            metadata[location] = await source.stat(key)
        return metadata[location]

    async def read_native_object(reference: ObjectRef) -> bytes:
        sources = {id(source): source for source in archive_objects.values()}
        source = None
        for candidate_source in sources.values():
            stat = await read_metadata(candidate_source, reference.key)
            if stat is not None:
                if stat.digest != reference.digest or stat.size != reference.size:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "object_cleanup", "reason": "native_object_stat_mismatch"},
                    )
                source = candidate_source
        if source is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "object_cleanup", "reason": "native_object_source_missing"},
            )
        encoded = await read_object(source, reference.key,
                                    expected_digest=reference.digest, expected_size=reference.size)
        protected.add(reference.key)
        return encoded

    async def expand_native_templates(record: StoredRecord, owner_store: StateStore) -> StoredRecord:
        """Resolve fixed leaves before decoding their complete offline templates."""
        owner_group = owner_store.storage_group
        value = decode_envelope(record.data).value["payload"]
        is_execution = record.kind == "execution"
        slots = execution_payload_slots(value) if is_execution else tool_payload_slots(value)
        restored = {}
        for path, payload in slots:
            event_reference = None if is_execution else native_tool_error_reference(payload)
            if event_reference is not None:
                from ._step_store import SqlStepStore
                opened = await owner_group.open_archive()
                if opened is None or opened[0] != event_reference.group_id:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                try:
                    parts = decode_key_components(record.key, RECORD_KEY_MAX_BYTES)
                    if len(parts) < 6 or parts[0] != "record" or parts[4] != record.kind:
                        raise ValueError("invalid typed owner address")
                    if native_store_key(parts[1], parts[2]) != event_reference.store_key:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    native = SqlStepStore.for_state_store(owner_store, namespace=parts[1], tenant_id=parts[2])
                    if native is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "object_cleanup", "reason": "native_template_store_missing"},
                        )
                    key = event_reference.run_id, event_reference.replay_key
                    events = await owner_store.read(lambda tx: native.read_fixed_events((key,), transaction=tx))
                    fields = value["fields"]
                    restored[event_reference] = restore_native_tool_error_payload(event_reference, events[key],
                        operation_id=fields["tool_operation_id"], tool_name=fields["tool_name"],
                        tool_call_id=fields["tool_call_id"], fence=record.lease_fence, error_code=fields["error_code"])
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "object_cleanup", "reason": "native_template_invalid"},
                    ) from error
                continue
            reference = ((native_user_input_reference(payload) or native_text_reference(payload))
                         if is_execution else (native_tool_arguments_reference(payload) or native_tool_result_reference(payload)))
            if reference is None or reference in restored:
                continue
            root = reference.root
            owner = native_groups.get(owner_group)
            if owner is None or owner[3] != root.group_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            try:
                parts = decode_key_components(record.key, RECORD_KEY_MAX_BYTES)
                if len(parts) < 6 or parts[0] != "record" or parts[4] != record.kind:
                    raise ValueError("invalid typed owner address")
                expected_store = native_store_key(parts[1], parts[2])
            except (ValueError, TypeError, IndexError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "native_template_refs_invalid"},
                ) from error
            if root.store_key != expected_store:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            closure, bodies = owner[:2]
            identities = closure.message_identities(root.store_key, root.slices)
            if len(identities) != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "native_template_identity_ambiguous"},
                )
            row = bodies.get((root.store_key, identities[0]))
            if row is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "native_template_row_missing"},
                )
            content = validate_native_message_content(row, group_id=root.group_id,
                content_scope=archive_content_scope(parts[1], parts[2]))
            encoded = (content.body if content.payload is None else
                       await read_attachment_payload(content.payload, read_object=read_native_object))
            raw = decode_payload_bytes(encoded, codec=content.compression,
                                       raw_digest=content.raw_digest, raw_size=content.raw_size)
            if is_execution:
                restored[reference] = (restore_native_user_input(reference, raw) if path == ("stored_user_input",)
                                       else restore_native_text_payload(reference, raw))
            elif path == "arguments_payload":
                restored[reference] = restore_native_tool_arguments_payload(reference, raw)
            else:
                restored[reference] = restore_native_tool_result_payload(reference, raw)
        return (expand_native_execution_content(record, restored) if is_execution
                else expand_native_tool_content(record, restored))

    async def visit(reference: ObjectRef, domain: PersistenceDomain, *, root: bool = True) -> None:
        source = source_for(domain, reference)
        if root:
            protected.add(reference.key)
        identity = id(source), reference.key, reference.digest, reference.size
        if identity in visited or not reference.key.startswith(_MANIFEST_PREFIXES):
            return
        visited.add(identity)
        payload = await read_object(source, reference.key,
                                    expected_digest=reference.digest, expected_size=reference.size)
        for nested_domain, nested in iter_runtime_object_dependencies(reference, payload, default_domain=domain):
            await visit(nested, nested_domain)

    async def collect(value: JsonValue, domain: PersistenceDomain, *, archive_owner: bool = True,
                      owner_group: object = None) -> None:
        require_known_retention(value)
        for root in iter_native_message_roots(value) if archive_owner else ():
            owner = native_groups.get(owner_group)
            if owner_group is not None and (owner is None or owner[3] != root.group_id):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            closure = native_closures.get(root.group_id)
            if closure is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "run_owner_closure_missing"},
                )
            closure.mark(root.store_key, root.slices)
        for root in iter_archive_roots(value) if archive_owner else ():
            closure = archive_closures.get(root.scope_id)
            if closure is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "native_owner_closure_missing"},
                )
            closure.mark(root)
        for scope, content_scope, identity in iter_archive_content_refs(value) if archive_owner else ():
            closure = archive_closures.get(scope)
            if closure is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "message_owner_closure_missing"},
                )
            closure.mark_content(scope, content_scope, identity)
        for source_domain, reference in iter_runtime_object_refs(value, default_domain=domain):
            await visit(reference, source_domain)
    capture_records, capture_values = await _capture_owners(partitions)
    retained_captures = _capture_closure(capture_records, capture_values, namespace=namespace, tenant_id=tenant_id)
    binding_contents = {key: content for closure in archive_closures.values()
                        for key, content in closure.binding_contents().items()}

    records_by_store: dict[StateStore, list[StoredRecord]] = {store: [] for store in partitions}
    for store, record in capture_records:
        records_by_store[store].append(record)
    for store, domain in partitions.items():
        for record in records_by_store[store]:
            require_known_retention(None if record.kind == "archive_content" else
                                    capture_retention_value(record) if record.kind in CAPTURE_RECORD_KINDS
                                    else record.data, state=record.state)
            if record.kind in CAPTURE_RECORD_KINDS:
                if capture_record_key(record) in retained_captures:
                    scope_namespace, scope_tenant = capture_record_scope(record)
                    semantic = expand_snapshot_capture(record, binding_contents,
                        namespace=scope_namespace, tenant_id=scope_tenant)
                    await collect(capture_retention_value(record), domain, owner_group=store.storage_group)
                    await collect(capture_retention_value(semantic), PersistenceDomain.TASK, archive_owner=False)
            elif record.kind not in {"evaluation_cleanup", "archive_content", "archive_sequence"}:
                await collect(dict(record.data), domain, owner_group=store.storage_group)
                if record.kind in {"execution", "tool_operation"}:
                    native_expanded = await expand_native_templates(record, store)
                    from .codec import pending_operation_reference
                    from .state import record_key
                    parts = decode_key_components(record.key, maximum=RECORD_KEY_MAX_BYTES)
                    identities = tuple(identity for _, payload in execution_payload_slots(
                        decode_envelope(record.data).value.get("payload"))
                        if (identity := pending_operation_reference(payload)) is not None)
                    keys = tuple(record_key(parts[1], parts[2], "checkpoint", "tool_operation", (identity,)) for identity in identities)
                    checkpoint_store = stores[PersistenceDomain.CHECKPOINT]
                    if keys and checkpoint_store.storage_group is not store.storage_group:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    rows = await checkpoint_store.read(lambda tx: tx.get_records(keys)) if keys else {}
                    owners = {}
                    for key, row in rows.items():
                        owners[key] = expand_tool_content(await expand_native_templates(row, checkpoint_store), binding_contents)
                    operations = pending_operation_values(record, owners, namespace=parts[1], tenant_id=parts[2])
                    semantic = expand_tool_content(expand_retained_execution_content(native_expanded, binding_contents,
                        operations=operations), binding_contents)
                    await collect(dict(semantic.data), domain, archive_owner=False)
        fact_cursor = None
        while True:
            facts = await store.read(lambda tx: tx.scan_facts_page(after=fact_cursor, limit=1000))
            for fact in facts:
                require_known_retention(fact.data, state=fact.state)
                await collect(dict(fact.data), domain, owner_group=store.storage_group)
            if len(facts) < 1000:
                break
            fact_cursor = FactScanCursor(facts[-1].stream_key, facts[-1].sequence)
        operation_cursor = None
        while True:
            operations = await store.read(lambda tx: tx.scan_operations_page(after=operation_cursor, limit=1000))
            for operation in operations:
                require_known_retention(operation.data, state=operation.state)
                await collect(dict(operation.data), domain, owner_group=store.storage_group)
            if len(operations) < 1000:
                break
            operation_cursor = OperationScanCursor(operations[-1].key)

    # Captures are public durable handles and need not occur in a state row.
    inspected: set[int] = set()
    for domain, source in object_stores.items():
        if id(source) in inspected:
            continue
        inspected.add(id(source))
        async for stat in cast(ObjectStoreInspection, source).list_objects():
            if (id(source), stat.key) not in candidate_locations and stat.key.startswith(_MANIFEST_PREFIXES):
                await visit(ObjectRef(source.store_id, stat.key, stat.digest, stat.size), domain, root=False)

    # Verify the entire retained native closure before any destructive work.
    for closure, bodies, domain, group_id, sequence_ids in native_groups.values():
        if not closure.retained_messages.issubset(bodies):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "object_cleanup", "reason": "retained_message_body_missing"},
            )
        for identity in closure.retained_messages:
            content = validate_native_message_content(bodies[identity], group_id=group_id)
            if content.payload is None:
                continue
            if group_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "retained_object_group_missing"},
                )

            encoded = await read_attachment_payload(content.payload, read_object=read_native_object)
            if len(encoded) != content.payload.size or hashlib.sha256(encoded).hexdigest() != content.payload.digest:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "object_cleanup", "reason": "retained_object_bytes_mismatch"},
                )
            decode_payload_bytes(encoded, codec=content.compression,
                                 raw_digest=content.raw_digest, raw_size=content.raw_size)

    for store, record in capture_records:
        if record.kind in CAPTURE_RECORD_KINDS and capture_record_key(record) not in retained_captures:
            await store.mutate(lambda tx: tx.delete_record(record.key,
                expected_storage_revision=record.storage_revision))

    for scope, closure in archive_closures.items():
        protected.update(reference.key for reference in closure.object_refs)
        unreachable = closure.unreachable_records
        archive = archive_stores[scope]
        for offset in range(0, len(unreachable), 1000):
            keys = tuple(record.key for record in unreachable[offset:offset + 1000])
            await archive.mutate(lambda tx, keys=keys: tx.delete_records(keys))

    # Metadata must stop referring to reclaimed bodies before external object
    # deletion. An unknown commit or cancellation leaves objects intact; the
    # outer guard invalidates cached content proofs before admitting writers.
    for group, (closure, bodies, domain, group_id, sequence_ids) in native_groups.items():
        from sqlalchemy import delete

        tables = native_message_sql_tables()
        unused = (
            (tables["ai_message_sequences"], sequence_ids - closure.retained_sequences),
            (tables["ai_messages"], bodies.keys() - closure.retained_messages),
        )
        if not any(identities for _, identities in unused):
            continue

        async def remove_native_content(session: "AsyncSession") -> None:
            for table, identities in unused:
                by_store: dict[str, list[str]] = {}
                for store_key, identity in sorted(identities):
                    by_store.setdefault(store_key, []).append(identity)
                for store_key, scoped_ids in by_store.items():
                    for offset in range(0, len(scoped_ids), 128):
                        batch = scoped_ids[offset:offset + 128]
                        removed = await session.execute(delete(table).where(
                            table.c.store_locator == native_store_locator(store_key),
                            table.c.store_key == store_key, table.c.sha256.in_(batch),
                        ))
                        if removed.rowcount != len(batch):
                            raise AIError(ErrorCode.STORAGE_CONFLICT)

        await group.context.run_mutation(remove_native_content, domain="steps.content_cleanup")

    deleted, missing, retained, blocked = [], [], [], []
    for candidate in selected:
        domain, reference = candidate
        source = source_for(domain, reference)
        if reference.key in protected:
            retained.append(candidate)
        elif (reference.key in foreign_ordinary_candidates or not isinstance(source, ObjectStoreDeletion)
              or len(deleted) + len(missing) >= limit):
            blocked.append(candidate)
        else:
            removed = await source.delete_object(reference.key, expected_digest=reference.digest)
            (deleted if removed else missing).append(candidate)
    return ObjectCleanupResult(tuple(deleted), tuple(missing), tuple(retained), tuple(blocked))


__all__ = ["CaptureCleanupResult", "ObjectCleanupResult", "purge_unreferenced_captures", "purge_unreferenced_objects"]
