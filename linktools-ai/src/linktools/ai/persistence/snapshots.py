#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded portable state snapshots and offline object maintenance."""

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from ._tool_operation_content import expand_tool_content, tool_content_size, expand_native_tool_content
from ._native_tool_result import restore_native_tool_result_payload
from ._native_tool_arguments import restore_native_tool_arguments_payload
from ._native_tool_error import restore_native_tool_error_payload
from ._pending_operation_reference import pending_operation_values
from ._execution_content import (ExecutionContent, expand_snapshot_execution_content, snapshot_execution_content_size,
    expand_native_execution_content, restore_native_text_payload)
from .codec import (decode_envelope, restore_native_user_input, execution_payload_slots, pending_operation_reference, native_text_reference, binding_reference,
    tool_payload_slots, native_tool_result_reference, native_tool_arguments_reference, native_user_input_reference, native_tool_error_reference)

from ..core import (
    JsonValue,
    canonical_json_bytes,
    canonical_sha256,
    validate_persistence_namespace,
    validate_tenant_id,
)
from ..errors import AIError, ErrorCode
from ..steps import native_store_locator, NativeStepSource, rekey_native_step_sources, encode_native_store_key
from ._step_backup import NativeStepBackup
from ._native_backup_projection import NativeBackupProjections
from ..storage import ObjectRef, ObjectStore, read_object
from ..task import TaskGraphAdmission, TaskGraphSubmission
from ._runtime_identity import task_graph_binding_capture_key
from ._run_registration import RunRegistrationStore, RunRegistrationReference, RunRegistrationCleanupResult
from pydantic import TypeAdapter
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai_harness.step_persistence import RunRecord
from ._native_event_reference import NativeEventReferences
from ._native_run_reference import is_native_run_reference
from ._step_contracts import AgentRunRecord
from ._sql import SqlStateStore
from ._turn_snapshot import (
    GENERIC_TURN_SNAPSHOT_KINDS, TURN_SNAPSHOT_KINDS, decode_turn_snapshot, execution_receipt_snapshot_record,
)
from ._turn_sql_schema import RUNTIME_TURN_SCOPE, unoccupied_turn_route
from ._ordinary_snapshot import (
    capture_ordinary_snapshot, decode_ordinary_snapshot, has_waiting_turns, ordinary_input_object_refs,
    ordinary_message_roots, rekey_ordinary_messages, require_waiting_checkpoints, restore_ordinary_snapshot,
)
from ._archive import archive_content_scope, ContentRecord
from ._message_root import NativeMessageRoot, NativeUserInputReference
from ._split_step_snapshot import (PairedSplitTerminalRestore, capture_split_source_pins,
                                   require_no_unpaired_split_pins)
from ..model.messages import canonical_structured_output, decode_model_message_payloads
from ..model.attachments import read_attachment_payload, attachment_payload_objects
from ._archive_closure import (
    ArchiveClosure,
    NativeMessageClosure,
    iter_native_message_roots, iter_native_event_references, rekey_native_event_references,
    rekey_native_message_roots,
    validate_native_message_content,
    iter_archive_content_refs,
    iter_archive_roots,
    rekey_archive_roots,
)
from ._payload import decode_payload_bytes
from .captures import (
    CAPTURE_RECORD_KINDS, capture_retention_value, map_capture_references, capture_state_closure,
    expand_snapshot_capture, snapshot_capture_size, restore_capture_value,
)
from ._capability_marker import has_capability_partition_marker
from ._plan import PersistenceDomain
from ._session_transcript import decode_session_input_reference, decode_session_transcript_root
from .state import (
    STREAM_KEY_MAX_BYTES,
    validate_stream_key,
    FactScanCursor,
    OperationScanCursor,
    RecordScanCursor,
    StateStorageGroup,
    StateStore,
    StateTransaction,
    state_store_key,
    SqlStateRowReader,
    SqlStateFactReader,
    SqlStateTransaction,
    StoredFact,
    StoredOperation,
    StoredRecord,
)
from ._snapshot import (
    SnapshotLimits,
    SnapshotExclusiveGuard,
    validate_snapshot_native_rows,
    encode_native_message_row, decode_native_message_row, encode_native_sequence_row, decode_native_sequence_row,
    snapshot_object_ref_payload as _object_ref_payload,
    snapshot_object_ref_from_payload as _object_ref_from_payload,
)
from ._object_cleanup import (
    ObjectCleanupResult, CaptureCleanupResult,
    purge_unreferenced_captures as _purge_unreferenced_captures,
    purge_unreferenced_objects as _purge_unreferenced_objects,
)
from ._snapshot_validation import (
    canonical_snapshot_indexes,
    validate_snapshot_domain,
    validate_snapshot_references,
)
from .codec import (
    _decode_enveloped_domain,
    _decode_step_envelope,
    iter_runtime_object_dependencies,
    decode_fact,
    decode_operation,
    decode_record,
    encode_fact,
    encode_operation,
    encode_record,
    _encode_step_envelope,
    iter_runtime_object_refs,
)


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession
    from ._step_store import SqlStepStore


def _require_turn_snapshot_partition(store: SqlStateStore, *, namespace: str, tenant_id: str) -> None:
    if store.store_key != state_store_key(namespace, tenant_id, "execution"):
        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)


class _SnapshotReader(Protocol):
    async def validate_trace_prefix(self, records: Sequence[StoredRecord], facts: Sequence[StoredFact]) -> None: ...

    async def scan_trace_events_page(
        self, *, after: tuple[bytes, int] | None, limit: int,
    ) -> tuple[tuple[bytes, int], tuple[StoredFact, ...]] | None: ...

    async def get_operation(self, key: bytes) -> StoredOperation | None: ...

    async def scan_records_page(
        self, *, after: RecordScanCursor | None, limit: int,
    ) -> tuple[StoredRecord, ...]: ...

    async def scan_facts_page(
        self, *, after: FactScanCursor | None, limit: int,
    ) -> tuple[StoredFact, ...]: ...

    async def scan_operations_page(
        self, *, after: OperationScanCursor | None, limit: int,
    ) -> tuple[StoredOperation, ...]: ...


class _StateSnapshotReader:
    def __init__(self, store: StateStore, *, native_run_scope: tuple[str, str] | None = None,
                 trace_scope: tuple[str, str] | None = None,
                 turn_scope: tuple[str, str] | None = None) -> None:
        from ._trace_event_store import SqlTraceEventStore
        self._store = store
        scope = trace_scope or native_run_scope
        self._trace_scope = scope
        self._turn_scope = turn_scope
        self._trace_events = (SqlTraceEventStore(store, namespace=scope[0], tenant_id=scope[1])
                              if scope is not None and isinstance(store, SqlStateStore) else None)
        self._native_events = (NativeEventReferences(store, namespace=native_run_scope[0], tenant_id=native_run_scope[1])
                               if native_run_scope is not None and isinstance(store, SqlStateStore) else None)

    async def validate_trace_prefix(self, records: Sequence[StoredRecord], facts: Sequence[StoredFact]) -> None:
        from .state import stream_key
        if self._trace_scope is None:
            return
        namespace, tenant_id = self._trace_scope
        streams = tuple(stream_key(namespace, tenant_id, "trace", "event", (
            _trace_run_id(record),
        )) for record in records if record.kind == "agent_run")
        counts = {}
        for fact in facts:
            if fact.kind == "step_event":
                counts[fact.stream_key] = counts.get(fact.stream_key, 0) + 1
                if fact.sequence != counts[fact.stream_key]:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "trace_event_sequence_has_gap_or_duplicate",
                        },
                    )
        if set(counts) - set(streams):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "trace_event_stream_not_in_prefix"},
            )
        for offset in range(0, len(streams), 128):
            batch = streams[offset:offset + 128]
            high_water = await self._store.read(lambda tx: tx.get_sequences(batch))
            if any(high_water.get(key, 0) != counts.get(key, 0) for key in batch):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "storage_snapshot", "reason": "trace_event_high_water_differs_from_count"},
                )

    async def get_operation(self, key: bytes) -> StoredOperation | None:
        return await self._store.read(lambda tx: tx.get_operation(key))

    async def scan_records_page(
        self, *, after: RecordScanCursor | None, limit: int,
    ) -> tuple[StoredRecord, ...]:
        return await self._store.read(lambda tx: tx.scan_records_page(after=after, limit=limit))

    async def scan_facts_page(
        self, *, after: FactScanCursor | None, limit: int,
    ) -> tuple[StoredFact, ...]:
        return await self._store.read(lambda tx: tx.scan_facts_page(after=after, limit=limit))

    async def capture_turn_records(
        self, *, budget: "_SnapshotCaptureBudget", page_size: int,
    ) -> tuple[StoredRecord, ...]:
        store, scope = self._store, self._turn_scope
        if scope is None or not isinstance(store, SqlStateStore):
            return ()
        _require_turn_snapshot_partition(store, namespace=scope[0], tenant_id=scope[1])
        return await self._capture_execution_receipts(store, scope=scope, budget=budget, page_size=page_size)

    async def _capture_execution_receipts(
        self, execution: SqlStateStore, *, scope: tuple[str, str], budget: "_SnapshotCaptureBudget", page_size: int,
    ) -> tuple[StoredRecord, ...]:
        from sqlalchemy import select
        from ..storage import TurnScopeIdentity
        from ._split_turn_anchor import SplitSessionTurnTransactions
        from ._turn_snapshot import _utc
        from ._turn_sql import SESSION, STANDALONE, SqlTurnRows

        metadata = execution.storage_group.metadata
        control = metadata.tables["ai_execution_records"]
        namespace, tenant_id = scope
        turn_scope = TurnScopeIdentity(namespace, tenant_id, RUNTIME_TURN_SCOPE)
        rows = SqlTurnRows(metadata, execution.store_key, turn_scope, coowned=True)
        statement = select(
            control.c.id, control.c.key, control.c.key_locator, control.c.kind, control.c.turn_slot_kind, control.c.turn_slot_key,
            control.c.turn_request_route, control.c.turn_receipt, control.c.turn_token, control.c.turn_fence,
            control.c.turn_revision, control.c.turn_expiry, control.c.turn_expiry.label("observed_at"),
            control.c.turn_occupied_route,
        ).where(
            control.c.store_key == execution.store_key, control.c.turn_receipt.is_not(None),
        ).order_by(control.c.id)
        captured: list[StoredRecord] = []
        after = 0
        while True:
            limit = budget.page_size(page_size)
            query = statement.where(control.c.id > after).limit(limit)

            async def read(transaction: StateTransaction):
                if not isinstance(transaction, SqlStateRowReader):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                page = await transaction.read_sql_rows(execution.context, query)
                for row in page:
                    split = row["turn_slot_kind"] == SESSION
                    if split:
                        proof, _ = SplitSessionTurnTransactions.parse_receipt(
                            row, scope=turn_scope, decode_time=_utc,
                        )
                    elif row["turn_slot_kind"] == STANDALONE:
                        proof, _ = rows.parse_standalone_control_receipt(row, decode_time=_utc)
                    else:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "storage_snapshot",
                                "reason": "native_control_receipt_route_unrecognized",
                            },
                        )
                    record = execution_receipt_snapshot_record(
                        row, proof, namespace=namespace, tenant_id=tenant_id, split_session=split,
                    )
                    budget.accept(encode_record(record))
                    captured.append(record)
                return len(page), page[-1]["id"] if page else 0

            count, after = await execution.read(read)
            if count < limit:
                return tuple(captured)

    async def capture_facts(
        self, *, budget: "_SnapshotCaptureBudget", page_size: int,
    ) -> tuple[StoredFact, ...] | None:
        if type(self._store) is not SqlStateStore:
            return None
        from sqlalchemy import and_, or_, select

        table = self._store.storage_group.metadata.tables["ai_state_facts"]
        facts: list[StoredFact] = []
        after = None
        while True:
            limit = budget.page_size(page_size)
            statement = select(table).where(table.c.store_key == self._store.store_key)
            if after is not None:
                locator, sequence = after
                statement = statement.where(
                    table.c.stream_locator >= locator,
                    or_(table.c.stream_locator > locator,
                        and_(table.c.stream_locator == locator, table.c.sequence > sequence)),
                )
            statement = statement.order_by(table.c.stream_locator, table.c.sequence).limit(limit)

            async def read(transaction: StateTransaction):
                if not isinstance(transaction, SqlStateFactReader):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                return await transaction.read_joined_facts(self._store.context, statement)

            page = await self._store.read(read)
            for fact, _ in page:
                budget.accept(encode_fact(fact))
                facts.append(fact)
            if len(page) < limit:
                break
            fact, row = page[-1]
            after = row["stream_locator"], fact.sequence
        # Capture is bounded and detached inside the group's read snapshot.
        # Preserve sequence order per stream for trace validation; the captured
        # reader performs the sole canonical raw-key sort before archive export.
        return tuple(facts)

    async def scan_trace_events_page(
        self, *, after: tuple[bytes, int] | None, limit: int,
    ) -> tuple[tuple[bytes, int], tuple[StoredFact, ...]] | None:
        if self._trace_events is None:
            return None
        async def read(transaction: StateTransaction):
            rows = await self._trace_events.scan(transaction, after=after, limit=limit,
                                                 native_events=self._native_events, full_source=True)
            if not rows:
                return None
            facts = tuple(self._trace_events.row_to_fact(row) for row in rows)
            if self._native_events is not None:
                facts = self._native_events.project_trace_facts(facts, rows=rows, full_source=True)
            return (rows[-1]["run_id"], rows[-1]["sequence"]), facts
        return await self._store.read(read)

    async def scan_operations_page(
        self, *, after: OperationScanCursor | None, limit: int,
    ) -> tuple[StoredOperation, ...]:
        return await self._store.read(lambda tx: tx.scan_operations_page(after=after, limit=limit))


@dataclass(frozen=True, slots=True)
class _CapturedSnapshotReader:
    records: tuple[StoredRecord, ...]
    facts: tuple[StoredFact, ...]
    operations: tuple[StoredOperation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "facts", tuple(sorted(self.facts, key=lambda value: (value.stream_key, value.sequence))))
        object.__setattr__(self, "records", tuple(sorted(self.records, key=lambda value: (value.kind, value.key))))

    async def validate_trace_prefix(self, records: Sequence[StoredRecord], facts: Sequence[StoredFact]) -> None:
        return None

    async def scan_trace_events_page(
        self, *, after: tuple[bytes, int] | None, limit: int,
    ) -> tuple[tuple[bytes, int], tuple[StoredFact, ...]] | None:
        return None

    async def get_operation(self, key: bytes) -> StoredOperation | None:
        index = bisect_left(self.operations, key, key=lambda value: value.key)
        return (self.operations[index] if index < len(self.operations)
                and self.operations[index].key == key else None)

    async def scan_records_page(self, *, after: RecordScanCursor | None, limit: int) -> tuple[StoredRecord, ...]:
        start = 0 if after is None else bisect_right(self.records, (after.kind, after.key),
                                                    key=lambda value: (value.kind, value.key))
        return self.records[start:start + limit]

    async def scan_facts_page(self, *, after: FactScanCursor | None, limit: int) -> tuple[StoredFact, ...]:
        start = 0 if after is None else bisect_right(self.facts, (after.stream_key, after.sequence),
                                                    key=lambda value: (value.stream_key, value.sequence))
        return self.facts[start:start + limit]

    async def scan_operations_page(self, *, after: OperationScanCursor | None, limit: int) -> tuple[StoredOperation, ...]:
        start = 0 if after is None else bisect_right(self.operations, after.key, key=lambda value: value.key)
        return self.operations[start:start + limit]


@dataclass(slots=True)
class _SnapshotCaptureBudget:
    """Bound the detached source inventory separately from final wire accounting."""

    limits: SnapshotLimits
    entries: int = 0
    byte_size: int = 0

    def page_size(self, requested: int) -> int:
        return min(requested, max(1, self.limits.max_entries - self.entries))

    def check_bytes(self, size: int) -> None:
        if self.byte_size + size > self.limits.max_bytes:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    def reserve_bytes(self, size: int) -> None:
        self.check_bytes(size)
        self.byte_size += size

    def accept(self, value: object) -> None:
        size = len(canonical_json_bytes(value))
        if self.entries + 1 > self.limits.max_entries or self.byte_size + size > self.limits.max_bytes:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        self.entries += 1
        self.byte_size += size


async def _capture_snapshot_reader(reader: _SnapshotReader, *, budget: _SnapshotCaptureBudget, page_size: int = 128, records_only: bool = False) -> _CapturedSnapshotReader:
    records, facts, operations = [], [], []
    cursor = None
    while True:
        limit = budget.page_size(page_size)
        page = await reader.scan_records_page(after=cursor, limit=limit)
        for value in page:
            if value.kind in {"history_association", "step_run"}:
                continue
            budget.accept(encode_record(value))
            records.append(value)
        if len(page) < limit:
            break
        cursor = RecordScanCursor(page[-1].kind, page[-1].key)
    if records_only:
        return _CapturedSnapshotReader(tuple(records), (), ())
    if type(reader) is _StateSnapshotReader:
        records.extend(await reader.capture_turn_records(budget=budget, page_size=page_size))
    captured_facts = (await reader.capture_facts(budget=budget, page_size=page_size)
                      if type(reader) is _StateSnapshotReader else None)
    if captured_facts is not None:
        facts.extend(captured_facts)
    else:
        cursor = None
        while True:
            limit = budget.page_size(page_size)
            page = await reader.scan_facts_page(after=cursor, limit=limit)
            for value in page:
                budget.accept(encode_fact(value))
                facts.append(value)
            if len(page) < limit:
                break
            cursor = FactScanCursor(page[-1].stream_key, page[-1].sequence)
    trace_cursor = None
    while True:
        limit = budget.page_size(page_size)
        page = await reader.scan_trace_events_page(after=trace_cursor, limit=limit)
        if page is None:
            break
        trace_cursor, events = page
        for value in events:
            budget.accept(encode_fact(value))
            facts.append(value)
        if len(events) < limit:
            break
    cursor = None
    while True:
        limit = budget.page_size(page_size)
        page = await reader.scan_operations_page(after=cursor, limit=limit)
        for value in page:
            budget.accept(encode_operation(value))
            operations.append(value)
        if len(page) < limit:
            break
        cursor = OperationScanCursor(page[-1].key)
    await reader.validate_trace_prefix(records, facts)
    return _CapturedSnapshotReader(tuple(records), tuple(facts), tuple(operations))


@dataclass(frozen=True, slots=True)
class _SnapshotArchive:
    scope_id: str
    domain: PersistenceDomain
    reader: _SnapshotReader


@dataclass(frozen=True, slots=True)
class _SnapshotExportSource:
    namespace: str
    tenant_id: str
    readers: Mapping[PersistenceDomain, _SnapshotReader]
    archives: AsyncIterator[_SnapshotArchive]
    object_stores: Mapping[PersistenceDomain, ObjectStore]
    archive_object_stores: Mapping[PersistenceDomain, ObjectStore]
    native_rows: Mapping[str, tuple[PersistenceDomain, list[dict[str, object]], list[dict[str, object]]]] | None = None
    native_checkpoints: Mapping[str, NativeStepBackup] | None = None
    native_projections: Mapping[str, _CapturedSnapshotReader] | None = None
    native_payloads: Mapping[str, Mapping[tuple[bytes, str], bytes]] | None = None
    run_registrations: Mapping[str, RunRecord] | None = None
    ordinary_sessions: dict[str, list[dict[str, object]]] | None = None
    ordinary_binding_archive: str | None = None
    split_step_terminals: Mapping[str, object] | None = None

    def archive_object_store(self, domain: PersistenceDomain) -> ObjectStore:
        return self.archive_object_stores[domain]


@dataclass(frozen=True, slots=True)
class SnapshotResources:
    """Explicit routed resources shared by snapshot and offline cleanup."""

    namespace: str
    tenant_id: str
    durable_domains: frozenset[PersistenceDomain]
    stores: Mapping[PersistenceDomain, StateStore]
    object_stores: Mapping[PersistenceDomain, ObjectStore]
    read_only: bool
    portable_export: bool = True
    archive_object_stores: Mapping[PersistenceDomain, ObjectStore] | None = None
    # Borrow the live mapping so cached maintenance sees later capability bindings.
    capability_stores: Mapping[str, StateStore] | None = None
    checkpoint_backup_source: Callable[[NativeStepSource], Awaitable["SqlStepStore"]] | None = None
    run_registrations: RunRegistrationStore | None = None
    # Internal cutover gate: restore is selectable only with the paired
    # exporter and a bound foreign transcript reader for this exact source.
    _paired_split_snapshot_ready: bool = False

    def archive_object_store(self, domain: PersistenceDomain) -> ObjectStore:
        return (self.archive_object_stores if self.archive_object_stores is not None else self.object_stores)[domain]


class RuntimeSnapshotOperations:
    """Operate on all routed state, including currently inactive domains."""

    def __init__(
        self,
        resources: SnapshotResources,
        *,
        require_ready: Callable[[], None],
    ) -> None:
        self._resources = resources
        self._require_ready = require_ready

    async def purge_unreferenced_run_registrations(
        self, candidates: tuple[str, ...], *,
        exclusive: Callable[[tuple[StateStorageGroup, ...]], AbstractAsyncContextManager[None]],
        complete_reference_stores: tuple[StateStore, ...] | None = None, limit: int = 100,
    ) -> RunRegistrationCleanupResult:
        """Explicit offline reclamation, never automatic domain-release GC.

        Supply every live State source borrowing this canonical owner, including
        external archives. The callback receives all distinct source groups and
        must drain and exclude all source users before yielding, including
        readers, snapshot exporters, and writers from preparation through
        publication, and hold that exclusion through scan and deletion. Neither
        this Runtime's routes nor an ordinary no-argument snapshot guard proves
        that authority. Omitted/empty inventories and SQL owners remain blocked.
        """
        self._require_ready()
        if self._resources.read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY)
        owner = self._resources.run_registrations
        known = (*self._resources.stores.values(), *(self._resources.capability_stores or {}).values())
        supplied = {store.storage_group for store in complete_reference_stores or ()}
        if (owner is None or self._resources.capability_stores
                or any(store.storage_group not in supplied for store in known)):
            return RunRegistrationCleanupResult(blocked=tuple(dict.fromkeys(candidates)))
        return await owner.purge_unreferenced(
            candidates, exclusive=exclusive, complete_reference_stores=complete_reference_stores, limit=limit,
        )

    async def purge_unreferenced_captures(
        self, candidates: tuple[str, ...], *, exclusive: SnapshotExclusiveGuard, limit: int = 100,
    ) -> CaptureCleanupResult:
        self._require_ready()
        if self._resources.read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY)
        return await _purge_unreferenced_captures(candidates,
            namespace=self._resources.namespace, tenant_id=self._resources.tenant_id,
            stores=self._resources.stores, capability_stores=self._resources.capability_stores,
            exclusive=exclusive, limit=limit)

    async def capture_objects(self, keys: tuple[str, ...]) -> tuple[tuple[PersistenceDomain, ObjectRef], ...]:
        """Read actual file references before capture metadata becomes cleanup work."""
        from .captures import read_capture_record, capture_record_value, input_capture_expiry_key
        from .codec import decode_domain
        self._require_ready()
        result = []
        store = self._resources.stores[PersistenceDomain.TASK]
        for key in keys:
            record = await read_capture_record(store, namespace=self._resources.namespace,
                tenant_id=self._resources.tenant_id, key=key)
            if record is not None:
                result.extend(iter_runtime_object_refs(capture_retention_value(record), default_domain=PersistenceDomain.TASK))
            marker = await read_capture_record(store, namespace=self._resources.namespace,
                tenant_id=self._resources.tenant_id, key=input_capture_expiry_key(key))
            if marker is not None:
                value = capture_record_value(marker)
                if "cleanup_objects" in value:
                    result.extend(decode_domain(value["cleanup_objects"], tuple[tuple[PersistenceDomain, ObjectRef], ...]))
        return tuple(dict.fromkeys(result))

    async def purge_unreferenced_objects(
        self, candidates: tuple[tuple[PersistenceDomain, ObjectRef], ...], *,
        exclusive: SnapshotExclusiveGuard, limit: int = 100,
    ) -> ObjectCleanupResult:
        """Purge core references only; known opaque capability partitions block cleanup.

        The exclusive guard must quiesce every source user. Historical raw
        custom writes without a durable marker require their original owner;
        an absent marker is not proof that arbitrary custom references are absent.
        """
        self._require_ready()
        if self._resources.read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY)
        return await _purge_unreferenced_objects(
            candidates, namespace=self._resources.namespace, tenant_id=self._resources.tenant_id,
            stores=self._resources.stores,
            object_stores=self._resources.object_stores,
            archive_object_stores=self._resources.archive_object_stores,
            capability_stores=self._resources.capability_stores,
            exclusive=exclusive, limit=limit,
        )

    async def export_snapshot(
        self,
        *,
        object_store: ObjectStore,
        limits: SnapshotLimits,
    ) -> ObjectRef:
        """Export this initialized read-only state as one bounded logical snapshot."""
        self._require_ready()
        if not self._resources.portable_export:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Capability persistence partitions are not supported by portable snapshots")
        if not self._resources.read_only:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        if not isinstance(limits, SnapshotLimits):
            raise TypeError("limits must be SnapshotLimits")
        if not self._resources.durable_domains:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

        capture_budget = _SnapshotCaptureBudget(limits)
        archive_sources = []
        native_rows = {}
        native_checkpoints = {}
        native_projections = {}
        run_registrations = {}
        native_payloads = {}
        ordinary_sessions = None
        ordinary_binding_archive = None
        split_step_terminals = None
        readers = {}
        groups = {}
        for domain in sorted(self._resources.durable_domains, key=lambda value: value.value):
            store = self._resources.stores[domain]
            groups.setdefault(store.storage_group, []).append((domain, store))
        split_source_group = None
        split_conversation_group = None
        if self._resources._paired_split_snapshot_ready:
            execution = self._resources.stores.get(PersistenceDomain.EXECUTION)
            checkpoint = self._resources.stores.get(PersistenceDomain.CHECKPOINT)
            conversation = self._resources.stores.get(PersistenceDomain.CONVERSATION)
            if (all(isinstance(store, SqlStateStore) for store in (execution, checkpoint, conversation))
                    and execution.storage_group is checkpoint.storage_group
                    and execution.storage_group is not conversation.storage_group
                    and {PersistenceDomain.EXECUTION, PersistenceDomain.CHECKPOINT,
                         PersistenceDomain.CONVERSATION}.issubset(self._resources.durable_domains)):
                split_source_group = execution.storage_group
                split_conversation_group = conversation.storage_group
        grouped = sorted(groups.items(), key=lambda item: item[0] is not split_conversation_group)
        for group, members in grouped:
            if not isinstance(group, StateStorageGroup):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            opened = await group.open_archive()
            native = None
            resolver = self._resources.checkpoint_backup_source
            if (opened is not None and resolver is not None
                    and any(domain is PersistenceDomain.EXECUTION and isinstance(store, SqlStateStore)
                            for domain, store in members)):
                from ._step_store import SqlStepStore
                native = await resolver(NativeStepSource(opened[0], SqlStepStore.scope_key(
                    namespace=self._resources.namespace, tenant_id=self._resources.tenant_id)))

            execution_bindings = None
            if PersistenceDomain.EXECUTION in {domain for domain, _ in members}:
                execution_bindings = ExecutionContent(self._resources.stores[PersistenceDomain.EXECUTION],
                    namespace=self._resources.namespace, tenant_id=self._resources.tenant_id)
                checkpoint_store = self._resources.stores.get(PersistenceDomain.CHECKPOINT)
                pending_source_available = (PersistenceDomain.CHECKPOINT in self._resources.durable_domains
                    and checkpoint_store is not None and checkpoint_store.storage_group is group)
                if pending_source_available:
                    execution_bindings.bind_pending_operation_source(checkpoint_store)
                async def read_execution_archive_object(reference: ObjectRef) -> bytes:
                    return await read_object(self._resources.archive_object_store(PersistenceDomain.EXECUTION),
                        reference.key, expected_digest=reference.digest, expected_size=reference.size)

                execution_bindings.bind_archive_object_reader(read_execution_archive_object)
                await execution_bindings.initialize(create=False)

            async def capture_group(transaction: object) -> None:
                nonlocal native, ordinary_sessions, ordinary_binding_archive, split_step_terminals
                roots = []
                event_references = []
                waiting_owner = None
                if group is split_source_group:
                    source_store = self._resources.stores[PersistenceDomain.EXECUTION]
                    from ._step_store import SqlStepStore

                    async def capture_source(tx: StateTransaction):
                        if not isinstance(tx, SqlStateRowReader):
                            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                        scope = SqlStepStore.scope_key(namespace=self._resources.namespace, tenant_id=self._resources.tenant_id)
                        table = group.metadata.tables["ai_step_runs"]
                        pins = await capture_split_source_pins(
                            tx, source_store.context, table, scope, accept=capture_budget.accept,
                        )
                        if not pins:
                            return None
                        if opened is None or native is None or native.store_key != scope or not native.backup_supported:
                            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                        backup = await native._capture_backup(
                            tx, accept=capture_budget.accept, validate_messages=False, paired_split=True,
                        )
                        return pins, backup

                    captured = await source_store.read(capture_source)
                    target_rows = None if ordinary_sessions is None else decode_ordinary_snapshot(
                        ordinary_sessions, tenant_id=self._resources.tenant_id, paired_split=True,
                    )
                    if captured is not None:
                        pins, backup = captured
                        scope = opened[0]
                        split_step_terminals = {
                            "source_group": scope, "pins": list(pins),
                        }
                        paired = PairedSplitTerminalRestore.decode(
                            split_step_terminals, target_rows, {scope: backup},
                            {scope: {"domain": PersistenceDomain.EXECUTION.value}},
                            conversation_group=ordinary_binding_archive,
                        )
                        native_checkpoints[scope] = backup
                        roots.extend(paired.roots)
                        roots.extend(backup.message_roots(scope))
                        for row in backup.runs:
                            _retain_run_registration(run_registrations, _run_from_native_row(row))
                    elif target_rows is not None and any(
                        row.get("split_source_receipt") is not None for row in target_rows["turns"]
                    ):
                        raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED, "Split Step target lost its source seal")
                for domain, store in members:
                    if group is not split_source_group and domain is PersistenceDomain.CHECKPOINT and isinstance(store, SqlStateStore):
                        table = group.metadata.tables.get("ai_step_runs")
                        if table is not None:
                            from ._step_store import SqlStepStore

                            async def require_closed_source(tx: StateTransaction):
                                if not isinstance(tx, SqlStateRowReader):
                                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                                await require_no_unpaired_split_pins(
                                    tx, store.context, table, SqlStepStore.scope_key(
                                        namespace=self._resources.namespace, tenant_id=self._resources.tenant_id,
                                    ),
                                )

                            await store.read(require_closed_source)
                    if domain is PersistenceDomain.CONVERSATION and isinstance(store, SqlStateStore):
                        captured_ordinary = await capture_ordinary_snapshot(
                            store, namespace=self._resources.namespace, tenant_id=self._resources.tenant_id,
                            accept=capture_budget.accept, page_size=capture_budget.page_size,
                            paired_split=group is split_conversation_group,
                        )
                        if captured_ordinary["sessions"] or captured_ordinary["turns"]:
                            ordinary_sessions = captured_ordinary
                            if captured_ordinary["turns"]:
                                if opened is None:
                                    raise AIError(
                                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                                        safe_details={
                                            "phase": "storage_snapshot",
                                            "reason": "session_turn_transcript_archive_missing",
                                        },
                                    )
                                ordinary_binding_archive = opened[0]
                            if has_waiting_turns(captured_ordinary):
                                waiting_owner = store
                            if group is split_conversation_group:
                                for row in captured_ordinary["turns"]:
                                    if row.get("split_source_receipt") is None:
                                        roots.extend(ordinary_message_roots({"turns": [row]}))
                            else:
                                roots.extend(ordinary_message_roots(captured_ordinary))
                    reader = _StateSnapshotReader(store,
                        native_run_scope=((self._resources.namespace, self._resources.tenant_id)
                                          if domain is PersistenceDomain.TRACE else None),
                        turn_scope=((self._resources.namespace, self._resources.tenant_id)
                                    if domain is PersistenceDomain.EXECUTION else None))
                    captured = await _capture_snapshot_reader(reader, budget=capture_budget)
                    readers[domain] = captured
                    for value in (*captured.records, *captured.facts, *captured.operations):
                        projected = (capture_retention_value(value) if isinstance(value, StoredRecord)
                                     and value.kind in CAPTURE_RECORD_KINDS else value.data)
                        roots.extend(iter_native_message_roots(projected))
                        event_references.extend(iter_native_event_references(projected))
                if PersistenceDomain.EXECUTION in {domain for domain, _ in members}:
                    from .contracts import ExecutionRecord
                    from ..agent import AgentBindingContract

                    execution_records = tuple(record for record in readers[PersistenceDomain.EXECUTION].records
                                              if record.kind == "execution")
                    if not pending_source_available and any(pending_operation_reference(payload) is not None
                            for record in execution_records
                            for _, payload in execution_payload_slots(decode_envelope(record.data).value["payload"])):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED,
                                      "Pending admission references require their durable checkpoint source")
                    for offset in range(0, len(execution_records), 1000):
                        for semantic_record in await execution_bindings.expand_many(
                                execution_records[offset:offset + 1000], reserve=capture_budget.reserve_bytes,
                                reserve_native=capture_budget.check_bytes):
                            execution = _decode_enveloped_domain(semantic_record.data, ExecutionRecord)
                            if not isinstance(execution.binding, AgentBindingContract) or not execution.restart_checkpoints:
                                continue
                            source = execution.native_step_source
                            resolver = self._resources.checkpoint_backup_source
                            if source is None or resolver is None:
                                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED,
                                              "Native StepStore backup requires an admitted portable producer source")
                            if opened is None or source.group_id != opened[0]:
                                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                            if source.group_id in native_checkpoints:
                                if native_checkpoints[source.group_id].store_key != source.store_key:
                                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                                continue
                            if native is None:
                                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                            execution_store = self._resources.stores[PersistenceDomain.EXECUTION]
                            if (not isinstance(execution_store, SqlStateStore)
                                    or native.storage_context.engine is not execution_store.context.engine
                                    or native.store_key != source.store_key or not native.backup_supported):
                                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                            async def capture_native(tx: StateTransaction) -> NativeStepBackup:
                                if not isinstance(tx, SqlStateRowReader):
                                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                                return await native.capture_backup(tx, accept=capture_budget.accept, validate_messages=False)
                            backup = await execution_store.read(capture_native)
                            native_checkpoints[source.group_id] = backup
                            for row in backup.runs:
                                _retain_run_registration(run_registrations, _run_from_native_row(row))
                            roots.extend(backup.message_roots(source.group_id))
                if waiting_owner is not None:
                    from ._step_store import SqlStepStore

                    checkpoint_store = self._resources.stores.get(PersistenceDomain.CHECKPOINT)
                    resolver = self._resources.checkpoint_backup_source
                    if (opened is None or resolver is None or checkpoint_store is None
                            or checkpoint_store.storage_group is not waiting_owner.storage_group
                            or PersistenceDomain.CHECKPOINT not in self._resources.durable_domains):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    scope, _ = opened
                    if scope not in native_checkpoints:
                        store_key = SqlStepStore.scope_key(
                            namespace=self._resources.namespace, tenant_id=self._resources.tenant_id,
                        )
                        if native is None:
                            native = await resolver(NativeStepSource(scope, store_key))
                        if (native is None or not native.backup_supported or native.store_key != store_key
                                or native.storage_context.engine is not waiting_owner.context.engine):
                            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

                        async def capture_waiting(tx: StateTransaction) -> NativeStepBackup:
                            if not isinstance(tx, SqlStateRowReader):
                                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                            return await native.capture_backup(tx, accept=capture_budget.accept, validate_messages=False)

                        backup = await waiting_owner.read(capture_waiting)
                        native_checkpoints[scope] = backup
                        for row in backup.runs:
                            _retain_run_registration(run_registrations, _run_from_native_row(row))
                        roots.extend(backup.message_roots(scope))
                    require_waiting_checkpoints(ordinary_sessions, {scope: native_checkpoints[scope]})
                if event_references:
                    if opened is None or any(ref.group_id != opened[0] for ref in event_references):
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    for reference in event_references:
                        _validate_native_partition(reference.store_key, self._resources.namespace, self._resources.tenant_id)
                    source = event_references[0]
                    if source.group_id not in native_checkpoints:
                        resolver = self._resources.checkpoint_backup_source
                        if resolver is None:
                            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                        if native is None:
                            native = await resolver(NativeStepSource(source.group_id, source.store_key))
                        owner_store = members[0][1]
                        if (not isinstance(owner_store, SqlStateStore) or native is None or not native.backup_supported
                                or native.storage_context.engine is not owner_store.context.engine
                                or native.store_key != source.store_key):
                            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                        async def capture_events(tx: StateTransaction) -> NativeStepBackup:
                            if not isinstance(tx, SqlStateRowReader):
                                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                            return await native.capture_backup(tx, accept=capture_budget.accept, validate_messages=False)
                        backup = await owner_store.read(capture_events)
                        native_checkpoints[source.group_id] = backup
                        for row in backup.runs:
                            _retain_run_registration(run_registrations, _run_from_native_row(row))
                        roots.extend(backup.message_roots(source.group_id))
                if (opened is not None and opened[0] in native_checkpoints
                        and PersistenceDomain.TRACE in {domain for domain, _ in members}):
                    trace = self._resources.stores[PersistenceDomain.TRACE]
                    physical = await _capture_snapshot_reader(_StateSnapshotReader(trace, trace_scope=(self._resources.namespace, self._resources.tenant_id)), budget=_SnapshotCaptureBudget(limits))
                    projected = readers[PersistenceDomain.TRACE]
                    records = {value.key: value for value in projected.records}
                    facts = {(value.stream_key, value.sequence): value for value in projected.facts}
                    validator = NativeBackupProjections(native_checkpoints[opened[0]],
                        namespace=self._resources.namespace, tenant_id=self._resources.tenant_id)
                    raw_records, raw_facts = [], []
                    for value in physical.records:
                        visible = records.get(value.key)
                        if visible is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "projected_record_missing_from_snapshot",
                                },
                            )
                        if value.data != visible.data:
                            if validator.validate(visible, value.data) != value:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={
                                        "phase": "storage_snapshot",
                                        "reason": "projected_record_does_not_match_visible_record",
                                    },
                                )
                            capture_budget.accept(encode_record(value))
                            raw_records.append(value)
                    for value in physical.facts:
                        visible = facts.get((value.stream_key, value.sequence))
                        if visible is None:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "projected_fact_missing_from_snapshot",
                                },
                            )
                        if value.data != visible.data:
                            if validator.validate(visible, value.data) != value:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={
                                        "phase": "storage_snapshot",
                                        "reason": "projected_fact_does_not_match_visible_fact",
                                    },
                                )
                            capture_budget.accept(encode_fact(value))
                            raw_facts.append(value)
                    if raw_records or raw_facts:
                        native_projections[opened[0]] = _CapturedSnapshotReader(tuple(raw_records), tuple(raw_facts), ())
                if opened is not None:
                    scope, archive = opened
                    domain, store = members[0]
                    archive_sources.append(_SnapshotArchive(scope, domain,
                        await _capture_snapshot_reader(_StateSnapshotReader(archive), budget=capture_budget, page_size=1000, records_only=True)))
                    if roots or scope in native_checkpoints:
                        if not isinstance(store, SqlStateStore) or any(root.group_id != scope for root in roots):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "native_message_root_has_wrong_store_or_scope",
                                },
                            )
                        for root in roots:
                            _validate_native_partition(root.store_key, self._resources.namespace, self._resources.tenant_id)
                        sequences, messages = await _read_native_messages(store, roots, budget=capture_budget)
                        native_domain = (PersistenceDomain.EXECUTION if scope in native_checkpoints
                                         and PersistenceDomain.EXECUTION in {item[0] for item in members} else domain)
                        native_rows[scope] = native_domain, sequences, messages
                elif roots:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "native_message_roots_without_open_archive",
                        },
                    )

            # Capture each physical group's roots and sources in the same read
            # view. Independent groups cannot share a database transaction.
            await group.read_many(tuple(store for _, store in members), capture_group)

        # Registrations are immutable and published before their references.
        # Read the detached closure after group snapshots to avoid nested owner sessions.
        references = [reference for domain, captured in readers.items() for record in captured.records
                      if (reference := _snapshot_run_reference(record, domain)) is not None]
        missing = tuple(dict.fromkeys(reference.run_id for reference in references
                                      if reference.run_id not in run_registrations))
        if missing:
            owner = self._resources.run_registrations
            if owner is None:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            for start in range(0, len(missing), 128):
                registrations = await owner.get_many(missing[start:start + 128])
                for identity in missing[start:start + 128]:
                    registration = registrations.get(identity)
                    if registration is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "storage_snapshot",
                                "reason": "referenced_run_registration_missing",
                            },
                        )
                    _retain_run_registration(run_registrations, registration)
                    capture_budget.accept(_run_json(registration))
        for reference in references:
            reference.project(run_registrations[reference.run_id])

        for scope, (domain, sequences, messages) in native_rows.items():
            native_payloads[scope] = await _capture_native_payloads(
                scope, sequences, messages, budget=capture_budget,
                objects=self._resources.archive_object_store(domain),
                backup=native_checkpoints.get(scope))

        async def archives() -> AsyncIterator[_SnapshotArchive]:
            for archive in archive_sources:
                yield archive

        source = _SnapshotExportSource(
            namespace=self._resources.namespace, tenant_id=self._resources.tenant_id,
            readers=readers, archives=archives(), object_stores=self._resources.object_stores,
            native_rows=native_rows, native_checkpoints=native_checkpoints, native_projections=native_projections, native_payloads=native_payloads,
            run_registrations=run_registrations,
            ordinary_sessions=ordinary_sessions, ordinary_binding_archive=ordinary_binding_archive,
            split_step_terminals=split_step_terminals,
            archive_object_stores=(self._resources.archive_object_stores
                                  if self._resources.archive_object_stores is not None
                                  else self._resources.object_stores),
        )
        return await _export_snapshot(source, object_store=object_store, limits=limits)


async def _export_snapshot(
    source: _SnapshotExportSource, *, object_store: ObjectStore, limits: SnapshotLimits,
) -> ObjectRef:
    if not isinstance(limits, SnapshotLimits):
        raise TypeError("limits must be SnapshotLimits")
    if not source.readers:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    for reader in source.readers.values():
        if await has_capability_partition_marker(reader):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Capability persistence partitions are not supported by portable snapshots")

    archive_closures: dict[str, ArchiveClosure] = {}
    archive_domains: dict[str, PersistenceDomain] = {}
    native_roots: dict[str, list[object]] = {}
    async for archive in source.archives:
        if archive.scope_id in archive_closures:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "duplicate_archive_scope_in_snapshot"},
            )
        records: list[StoredRecord] = []
        cursor = None
        while True:
            page = await archive.reader.scan_records_page(after=cursor, limit=1000)
            records.extend(page)
            if len(page) < 1000:
                break
            cursor = RecordScanCursor(page[-1].kind, page[-1].key)
        archive_closures[archive.scope_id] = ArchiveClosure(archive.scope_id, records)
        archive_domains[archive.scope_id] = archive.domain

    domains: dict[str, dict[str, list[object]]] = {}
    snapshot_records: dict[PersistenceDomain, tuple[StoredRecord, ...]] = {}
    snapshot_facts: dict[PersistenceDomain, tuple[StoredFact, ...]] = {}
    objects: list[dict[str, object]] = []
    binding_budget = _SnapshotCaptureBudget(limits)
    copied_objects: set[tuple[str, str, str, int]] = set()
    entry_count = 0
    object_bytes = 0

    def accept(value: object) -> object:
        nonlocal entry_count
        entry_count += 1
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        return value

    async def copy_reference(
        source_domain: PersistenceDomain,
        reference: ObjectRef,
        *, encoded: bytes | None = None,
    ) -> None:
        nonlocal entry_count, object_bytes
        identity = (
            source_domain.value,
            reference.key,
            reference.digest,
            reference.size,
        )
        if identity in copied_objects:
            return
        entry_count += 1
        object_bytes += reference.size
        if (
            entry_count > limits.max_entries
            or object_bytes > limits.max_bytes
        ):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        source_store = (source.archive_object_store(source_domain) if reference.key.startswith("v1/archive/")
                        else source.object_stores[source_domain])
        key = (
            "v1/runtime-storage-object/"
            f"{source_domain.value}/{reference.digest}"
        )
        await object_store.put(
            key,
            source_store.open(reference.key) if encoded is None else _snapshot_chunk(encoded),
            expected_size=reference.size,
            expected_digest=reference.digest,
        )
        objects.append(
            {
                "domain": source_domain.value,
                "source": _object_ref_payload(reference),
                "content": _object_ref_payload(
                    ObjectRef(
                        object_store.store_id,
                        key,
                        reference.digest,
                        reference.size,
                    )
                ),
            }
        )
        copied_objects.add(identity)
        if reference.key.startswith(
            (
                "v1/asset-snapshot/",
            )
        ):
            payload = await read_object(
                source_store,
                reference.key,
                expected_digest=reference.digest,
                expected_size=reference.size,
            )
            for nested_domain, nested in iter_runtime_object_dependencies(
                reference,
                payload,
                default_domain=source_domain,
            ):
                await copy_reference(nested_domain, nested)

    async def copy_references(encoded: object, domain: PersistenceDomain, *, archive_owner: bool = True) -> None:
        if archive_owner:
            _mark_archive_value(archive_closures, encoded)
            for root in iter_native_message_roots(encoded):
                _validate_native_partition(root.store_key, source.namespace, source.tenant_id)
                native_roots.setdefault(root.group_id, []).append(root)
        for source_domain, reference in iter_runtime_object_refs(
            encoded,
            default_domain=domain,
        ):
            await copy_reference(source_domain, reference)

    # Decode the checkpoint owner before its execution references. Reuse the
    # normal inventory pass rather than scanning and hydrating every store twice.
    pending_owners = {}

    for domain in sorted(source.readers, key=lambda item: (item is not PersistenceDomain.CHECKPOINT, item.value)):
        store = source.readers[domain]
        raw_domain: dict[str, list[object]] = {
            "records": [],
            "facts": [],
            "operations": [],
            "sequences": [],
        }
        domain_records: list[StoredRecord] = []
        binding_contents = {key: content for closure in archive_closures.values()
                            for key, content in closure.binding_contents().items()}
        domain_facts: list[StoredFact] = []
        domain_operations: list[StoredOperation] = []

        record_cursor: RecordScanCursor | None = None
        while True:
            page = await store.scan_records_page(after=record_cursor, limit=128)
            if not page:
                break
            for value in page:
                semantic_value = _expand_snapshot_native_content(value,
                    {group: (rows[1], rows[2]) for group, rows in (source.native_rows or {}).items()},
                    source.native_payloads or {}, namespace=source.namespace, tenant_id=source.tenant_id,
                    event_backups=source.native_checkpoints or {})
                semantic_value = _expand_run_reference(semantic_value, source.run_registrations or {}, domain)
                semantic_value = expand_snapshot_execution_content(semantic_value, binding_contents,
                    namespace=source.namespace, tenant_id=source.tenant_id, reserve=binding_budget.reserve_bytes,
                    operations=pending_operation_values(value, pending_owners, namespace=source.namespace, tenant_id=source.tenant_id))
                semantic_value = expand_tool_content(semantic_value, binding_contents,
                    content_scope=archive_content_scope(source.namespace, source.tenant_id), reserve=binding_budget.reserve_bytes)
                semantic_value = expand_snapshot_capture(semantic_value, binding_contents,
                    namespace=source.namespace, tenant_id=source.tenant_id, reserve=binding_budget.reserve_bytes)
                if domain is PersistenceDomain.EXECUTION and value.kind == "execution":
                    from .contracts import ExecutionRecord
                    execution = _decode_enveloped_domain(semantic_value.data, ExecutionRecord)
                    from ..agent import AgentBindingContract
                    if (isinstance(execution.binding, AgentBindingContract) and execution.restart_checkpoints
                            and (execution.native_step_source is None
                                 or execution.native_step_source.group_id not in (source.native_checkpoints or {})
                                 or source.native_checkpoints[execution.native_step_source.group_id].store_key
                                 != execution.native_step_source.store_key)):
                        raise AIError(
                            ErrorCode.SNAPSHOT_UNSUPPORTED,
                            "Native StepPersistence executions require a consistent database and StepStore backup; "
                            "portable snapshots do not include the external StepStore.",
                        )
                if domain is PersistenceDomain.CHECKPOINT and value.kind == "tool_operation":
                    pending_owners[value.key] = semantic_value
                domain_records.append(semantic_value)
                encoded = encode_record(value)
                raw_domain["records"].append(accept(encoded))
                if value.kind in CAPTURE_RECORD_KINDS:
                    if value.kind == "input_capture":
                        await restore_capture_value(semantic_value, read_object=lambda ref: read_object(
                            source.object_stores[PersistenceDomain.TASK], ref.key,
                            expected_digest=ref.digest, expected_size=ref.size))
                    _mark_archive_value(archive_closures, capture_retention_value(value))
                    await copy_references(capture_retention_value(semantic_value), domain, archive_owner=False)
                elif value.kind != "evaluation_cleanup":
                    await copy_references(encoded, domain)
                    if value.kind in {"execution", "tool_operation"}:
                        await copy_references(encode_record(semantic_value), domain, archive_owner=False)
            last = page[-1]
            record_cursor = RecordScanCursor(last.kind, last.key)
            if len(page) < 128:
                break

        fact_cursor: FactScanCursor | None = None
        while True:
            page = await store.scan_facts_page(after=fact_cursor, limit=128)
            if not page:
                break
            for value in page:
                domain_facts.append(value)
                encoded = encode_fact(value)
                raw_domain["facts"].append(accept(encoded))
                await copy_references(encoded, domain)
            last = page[-1]
            fact_cursor = FactScanCursor(last.stream_key, last.sequence)
            if len(page) < 128:
                break

        operation_cursor: OperationScanCursor | None = None
        while True:
            page = await store.scan_operations_page(after=operation_cursor, limit=128)
            if not page:
                break
            for value in page:
                domain_operations.append(value)
                encoded = encode_operation(value)
                raw_domain["operations"].append(accept(encoded))
                await copy_references(encoded, domain)
            operation_cursor = OperationScanCursor(page[-1].key)
            if len(page) < 128:
                break

        sequences = canonical_snapshot_indexes(
            namespace=source.namespace,
            tenant_id=source.tenant_id,
            domain=domain,
            records=tuple(domain_records),
            facts=tuple(domain_facts),
            operations=tuple(domain_operations),
        )
        for key in sorted(sequences):
            raw_domain["sequences"].append(
                accept({"stream_key": key.hex(), "value": sequences[key]})
            )

        domains[domain.value] = raw_domain
        snapshot_records[domain] = tuple(domain_records)
        snapshot_facts[domain] = tuple(domain_facts)

    validate_snapshot_references(snapshot_records, snapshot_facts)
    capture_state_closure(tuple(record for records in snapshot_records.values() for record in records),
        values=tuple(dict(fact.data) for facts in snapshot_facts.values() for fact in facts),
        namespace=source.namespace, tenant_id=source.tenant_id, require_bindings=True)
    if source.ordinary_sessions is not None:
        _mark_ordinary_bindings(
            archive_closures, source.ordinary_binding_archive, source.ordinary_sessions,
            namespace=source.namespace, tenant_id=source.tenant_id,
        )
    archives = []
    for scope, closure in archive_closures.items():
        domain = archive_domains[scope]
        retained = closure.retained_records
        if not closure.has_roots:
            continue
        for reference in closure.object_refs:
            await copy_reference(domain, reference)
        for record in retained:
            if record.kind == "archive_content":
                content = ContentRecord.from_record(record)
                encoded = await _read_content_payload(content, lambda ref: read_object(
                    source.archive_object_store(domain), ref.key, expected_digest=ref.digest, expected_size=ref.size))
                _validate_archive_content(content, encoded)
        archives.append({"scope_id": scope, "domain": domain.value,
                         "records": [accept(encode_record(record)) for record in retained]})
    native_checkpoints = []
    for group_id, backup in (source.native_checkpoints or {}).items():
        native_roots.setdefault(group_id, []).extend(backup.message_roots(group_id))
        raw = _encode_checkpoint_registration_refs(backup, source.run_registrations or {})
        for name in ("run_refs", "events", "snapshots"):
            for row in raw[name]:
                accept(row)
        native_checkpoints.append({"group_id": group_id, **raw})
    if source.ordinary_sessions is not None:
        for root in ordinary_message_roots(source.ordinary_sessions):
            _validate_native_partition(root.store_key, source.namespace, source.tenant_id)
            native_roots.setdefault(root.group_id, []).append(root)
    native_messages = []
    for group_id, roots in native_roots.items():
        owner = (source.native_rows or {}).get(group_id)
        if owner is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "retained_native_rows_missing"},
            )
        domain, sequences, messages = owner
        closure = NativeMessageClosure(sequences)
        for root in roots:
            closure.mark(root.store_key, root.slices)
        retained_sequences = [row for row in sequences if (row["store_key"], row["sha256"]) in closure.retained_sequences]
        retained_messages = [row for row in messages if (row["store_key"], row["sha256"]) in closure.retained_messages]
        if {(row["store_key"], row["sha256"]) for row in retained_messages} != closure.retained_messages:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "retained_message_rows_incomplete"},
            )
        for row in retained_messages:
            captured = (source.native_payloads or {}).get(group_id)
            if captured is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "storage_snapshot", "reason": "retained_native_checkpoint_payload_missing"},
                )
            encoded = captured[(row["store_key"], row["sha256"])]
            content = ContentRecord.from_native_row(row)
            if content.payload is not None and content.payload.encoding == "json-attachments":
                for reference, data in attachment_payload_objects(encoded, content.payload):
                    await copy_reference(domain, reference, encoded=data)
        native_messages.append({"group_id": group_id, "domain": domain.value,
                                "sequences": [accept(encode_native_sequence_row(row)) for row in retained_sequences],
                                "messages": [accept(encode_native_message_row(row)) for row in retained_messages]})
    if source.ordinary_sessions is not None:
        for reference in ordinary_input_object_refs(
            source.ordinary_sessions, namespace=source.namespace, tenant_id=source.tenant_id,
        ):
            if PersistenceDomain.EXECUTION not in source.object_stores:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            await copy_reference(PersistenceDomain.EXECUTION, reference)
    manifest = {
        "kind": "runtime-storage-snapshot",
        "format_version": 4 if source.ordinary_sessions is not None else 1,
        "namespace": source.namespace,
        "tenant_id": source.tenant_id,
        "domains": domains,
        "run_registrations": [accept(_run_json(run)) for run in sorted(
            (source.run_registrations or {}).values(), key=lambda item: item.run_id)],
        "archives": archives,
        "native_messages": native_messages,
        "native_checkpoints": native_checkpoints,
        "native_projections": [{"group_id": group_id,
            "records": [accept(encode_record(value)) for value in projected.records],
            "facts": [accept(encode_fact(value)) for value in projected.facts]}
            for group_id, projected in (source.native_projections or {}).items()],
        "objects": objects,
    }
    if source.ordinary_sessions is not None:
        manifest["ordinary_sessions"] = {
            name: [accept(row) for row in rows]
            for name, rows in source.ordinary_sessions.items()
        }
    if source.ordinary_binding_archive is not None:
        manifest["ordinary_binding_archive"] = source.ordinary_binding_archive
    if source.split_step_terminals is not None:
        manifest["split_step_terminals"] = source.split_step_terminals
    for optional in ("native_messages", "native_checkpoints", "native_projections"):
        if not manifest[optional]:
            del manifest[optional]
    payload = canonical_json_bytes(manifest)
    budget_entries, budget_bytes = snapshot_manifest_usage(manifest)
    if budget_entries > limits.max_entries or len(payload) + budget_bytes > limits.max_bytes:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    digest = hashlib.sha256(payload).hexdigest()
    key = f"v{manifest['format_version']}/runtime-storage-snapshot/{digest}"
    await _put_snapshot_object(object_store, key, payload)
    return ObjectRef(object_store.store_id, key, digest, len(payload))

def parse_storage_snapshot_manifest(payload: bytes) -> dict[str, object]:
    """Decode the manifest shared by portable snapshot publication and restore."""
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "storage_snapshot_manifest_not_utf8_json"},
        ) from error
    if not isinstance(manifest, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "storage_snapshot_manifest_not_object"},
        )
    if manifest.get("kind") != "runtime-storage-snapshot":
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    format_version = manifest.get("format_version")
    if (
        isinstance(format_version, bool)
        or not isinstance(format_version, int)
        or format_version < 1
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "storage_snapshot_format_version_invalid"},
        )
    if format_version not in (1, 4) or (format_version == 4) != ("ordinary_sessions" in manifest):
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    if not isinstance(manifest.get("domains"), dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "storage_snapshot_domains_not_object"},
        )
    return manifest


async def restore_snapshot(
    ref: ObjectRef,
    *,
    object_store: ObjectStore,
    root: str | Path,
    limits: SnapshotLimits,
    open_target: Callable[[Path, str, str], AbstractAsyncContextManager[SnapshotResources]],
) -> None:
    """Restore bounded logical state through an owned target resource scope."""
    if not isinstance(limits, SnapshotLimits):
        raise TypeError("limits must be SnapshotLimits")
    if ref.store_id != object_store.store_id:
        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
    if ref.size > limits.max_bytes:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    payload = await read_object(
        object_store,
        ref.key,
        expected_digest=ref.digest,
        expected_size=ref.size,
    )
    manifest = parse_storage_snapshot_manifest(payload)
    format_version = manifest["format_version"]
    namespace = manifest.get("namespace")
    tenant_id = manifest.get("tenant_id")
    if not isinstance(namespace, str) or not isinstance(tenant_id, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "storage_snapshot_namespace_or_tenant_invalid"},
        )
    namespace = validate_persistence_namespace(namespace)
    tenant_id = validate_tenant_id(tenant_id)

    budget_entries, budget_bytes = snapshot_manifest_usage(manifest)
    if budget_entries > limits.max_entries or len(payload) + budget_bytes > limits.max_bytes:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    raw_split_pairs = manifest.get("split_step_terminals")
    if "split_step_terminals" in manifest and raw_split_pairs is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "split_terminal_entries_explicitly_null"},
        )
    ordinary_sessions = (
        decode_ordinary_snapshot(
            manifest["ordinary_sessions"], tenant_id=tenant_id, paired_split=raw_split_pairs is not None,
        ) if format_version == 4 else None
    )
    if ordinary_sessions is not None and (
        not ordinary_sessions["sessions"] or PersistenceDomain.CONVERSATION.value not in manifest["domains"]
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "storage_snapshot",
                "reason": "ordinary_sessions_missing_or_without_conversation_domain",
            },
        )
    ordinary_binding_archive = manifest.get("ordinary_binding_archive")
    if ordinary_sessions is None and "ordinary_binding_archive" in manifest:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "ordinary_binding_archive_without_sessions"},
        )
    run_registrations = _decode_run_registrations(manifest.get("run_registrations", []))
    raw_domains = manifest["domains"]
    raw_objects = manifest.get("objects", [])
    if not isinstance(raw_objects, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "storage_snapshot_objects_not_list"},
        )

    raw_archives = manifest.get("archives", [])
    if not isinstance(raw_archives, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "archive_closures_not_list"},
        )
    archive_closures: dict[str, ArchiveClosure] = {}
    archive_domains: dict[str, PersistenceDomain] = {}
    entry_count = len(raw_objects) + len(run_registrations)
    for item in raw_archives:
        if not isinstance(item, dict) or set(item) != {"scope_id", "domain", "records"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "archive_closure_fields_invalid"},
            )
        scope, records = item["scope_id"], item["records"]
        if not isinstance(scope, str) or not scope or scope in archive_closures or not isinstance(records, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "archive_closure_scope_duplicate_or_fields_invalid",
                },
            )
        try:
            archive_domains[scope] = PersistenceDomain(item["domain"])
        except (ValueError, TypeError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "archive_closure_domain_invalid"},
            ) from error
        archive_closures[scope] = ArchiveClosure(scope, tuple(decode_record(record) for record in records))
        entry_count += len(records)
    if entry_count > limits.max_entries:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    ordinary_bindings = (
        _mark_ordinary_bindings(
            archive_closures, ordinary_binding_archive, ordinary_sessions,
            namespace=namespace, tenant_id=tenant_id,
        ) if ordinary_sessions is not None else set()
    )
    raw_native = manifest.get("native_messages", [])
    if not isinstance(raw_native, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_message_groups_not_list"},
        )
    native_closures = {}
    native_entries = {}
    for entry in raw_native:
        if (not isinstance(entry, dict) or set(entry) != {"group_id", "domain", "sequences", "messages"}
                or not isinstance(entry["group_id"], str) or not entry["group_id"]
                or entry["group_id"] in native_entries
                or not isinstance(entry["sequences"], list) or not isinstance(entry["messages"], list)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_group_fields_invalid"},
            )
        try:
            PersistenceDomain(entry["domain"])
        except (ValueError, TypeError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_group_domain_invalid"},
            ) from error
        entry_count += len(entry["sequences"]) + len(entry["messages"])
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        validate_snapshot_native_rows(entry["sequences"], entry["messages"])
        entry = {**entry, "sequences": [decode_native_sequence_row(row) for row in entry["sequences"]],
                 "messages": [decode_native_message_row(row) for row in entry["messages"]]}
        native_closures[entry["group_id"]] = NativeMessageClosure(entry["sequences"])
        native_entries[entry["group_id"]] = entry
    ordinary_roots = tuple(ordinary_message_roots(ordinary_sessions)) if ordinary_sessions is not None else ()
    ordinary_group_ids = {root.group_id for root in ordinary_roots}
    structured_turns: dict[str, list[tuple[NativeMessageRoot, list[int]]]] = {}
    native_inputs: dict[str, list[NativeUserInputReference]] = {}
    if ordinary_sessions is not None:
        for row in ordinary_sessions["turns"]:
            prompt = decode_session_input_reference(row["request_json"], row["turn_id"].decode("utf-8"))
            if prompt is not None:
                if prompt.root.group_id != ordinary_binding_archive or row.get("split_source_receipt") is not None:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                native_inputs.setdefault(prompt.root.group_id, []).append(prompt)
            if row["state"] == "succeeded" and "output_ref" in row["result_json"]:
                result = row["result_json"]
                transcript_root = decode_session_transcript_root(result)
                structured_turns.setdefault(transcript_root.group_id, []).append((transcript_root, result["output_ref"]))
    for transcript_root in ordinary_roots:
        _validate_native_partition(transcript_root.store_key, namespace, tenant_id)
        closure = native_closures.get(transcript_root.group_id)
        if closure is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_groups_missing_archive_closure"},
            )
        closure.mark(transcript_root.store_key, transcript_root.slices)
    raw_checkpoints = manifest.get("native_checkpoints", [])
    if not isinstance(raw_checkpoints, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_groups_not_list"},
        )
    native_checkpoints = {}
    for entry in raw_checkpoints:
        if not isinstance(entry, dict) or not isinstance(entry.get("group_id"), str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_group_fields_invalid"},
            )
        group_id = entry["group_id"]
        if group_id in native_checkpoints or group_id not in native_entries:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "native_checkpoint_group_duplicate_or_without_message_group",
                },
            )
        from ._step_store import SqlStepStore
        try:
            backup = _decode_checkpoint_registration_refs(entry, run_registrations)
            SqlStepStore.validate_backup(backup)
        except (TypeError, ValueError, KeyError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_bundle_decode_failed"},
            ) from error
        _validate_native_partition(backup.store_key, namespace, tenant_id)
        native_checkpoints[group_id] = backup
        entry_count += len(backup.runs) + len(backup.events) + len(backup.snapshots)
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        for message_root in backup.message_roots(group_id):
            native_closures[group_id].mark(message_root.store_key, message_root.slices)
    paired_split = PairedSplitTerminalRestore.decode(
        raw_split_pairs, ordinary_sessions, native_checkpoints, native_entries,
        conversation_group=ordinary_binding_archive,
    )
    local_ordinary_roots = tuple(root for root in ordinary_roots
                                 if paired_split is None or root.group_id != paired_split.source_group)
    if any(root.group_id != ordinary_binding_archive for root in local_ordinary_roots):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "storage_snapshot",
                "reason": "ordinary_session_transcript_outside_binding_archive",
            },
        )
    if paired_split is not None and set(ordinary_roots) - set(local_ordinary_roots) != set(paired_split.projected_roots):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "storage_snapshot",
                "reason": "split_projected_roots_differ_from_nonlocal_transcript_roots",
            },
        )
    waiting_checkpoint_group = (
        require_waiting_checkpoints(ordinary_sessions, native_checkpoints)
        if ordinary_sessions is not None else None
    )
    if waiting_checkpoint_group is not None and PersistenceDomain.CHECKPOINT.value not in raw_domains:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "waiting_checkpoint_has_no_checkpoint_domain"},
        )
    object_bytes = 0
    expected_objects: set[tuple[str, str, str, int]] = set()
    if ordinary_sessions is not None:
        expected_objects.update(
            (PersistenceDomain.EXECUTION.value, reference.key, reference.digest, reference.size)
            for reference in ordinary_input_object_refs(ordinary_sessions, namespace=namespace, tenant_id=tenant_id)
        )
    required_checkpoint_groups = {waiting_checkpoint_group} if waiting_checkpoint_group is not None else set()
    if paired_split is not None:
        required_checkpoint_groups.add(paired_split.source_group)
        entry_count += len(paired_split.pairs)
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    decoded_domains: dict[
        PersistenceDomain,
        tuple[
            tuple[StoredRecord, ...],
            tuple[StoredFact, ...],
            tuple[StoredOperation, ...],
            Mapping[bytes, int],
        ],
    ] = {}

    actual_objects: set[tuple[str, str, str, int]] = set()
    decoded_objects: list[tuple[PersistenceDomain, ObjectRef, ObjectRef]] = []
    decoded_by_identity: dict[
        tuple[str, str, str, int],
        tuple[PersistenceDomain, ObjectRef, ObjectRef],
    ] = {}
    for raw_object in raw_objects:
        if not isinstance(raw_object, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_object_entry_not_object"},
            )
        try:
            domain = PersistenceDomain(raw_object["domain"])
            source = _object_ref_from_payload(raw_object["source"])
            content_ref = _object_ref_from_payload(raw_object["content"])
        except (KeyError, TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_object_reference_fields_invalid"},
            ) from error
        if source.digest != content_ref.digest or source.size != content_ref.size:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "snapshot_object_source_and_target_size_or_digest_differ",
                },
            )
        identity = (domain.value, source.key, source.digest, source.size)
        if identity in actual_objects:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "duplicate_snapshot_object_source_identity"},
            )
        actual_objects.add(identity)
        decoded = (domain, source, content_ref)
        decoded_objects.append(decoded)
        decoded_by_identity[identity] = decoded
        object_bytes += content_ref.size
        if len(payload) + object_bytes > limits.max_bytes:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    native_encoded_payloads = {}
    for group_id, entry in native_entries.items():
        checkpoint_payloads = {}
        native_encoded_payloads[group_id] = {}
        closure = native_closures[group_id]
        for row in entry["messages"]:
            content = validate_native_message_content(row, group_id=group_id,
                content_scope=archive_content_scope(namespace, tenant_id))
            async def resolve(reference: ObjectRef) -> bytes:
                identity = entry["domain"], reference.key, reference.digest, reference.size
                expected_objects.add(identity)
                decoded = decoded_by_identity.get(identity)
                if decoded is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "snapshot_attachment_not_in_object_catalog",
                        },
                    )
                content_ref = decoded[2]
                return await read_object(object_store, content_ref.key,
                                         expected_digest=content_ref.digest, expected_size=content_ref.size)
            encoded = await _read_content_payload(content, resolve)
            _validate_archive_content(content, encoded)
            native_encoded_payloads[group_id][(row["store_key"], row["sha256"])] = encoded
            if group_id in native_checkpoints or group_id in ordinary_group_ids:
                raw = decode_payload_bytes(encoded, codec=content.compression,
                                           raw_digest=content.raw_digest, raw_size=content.raw_size)
                decode_model_message_payloads((raw,))
                checkpoint_payloads[(row["store_key"], row["sha256"])] = raw
        if group_id in native_checkpoints:
            _validate_native_checkpoint_payloads(native_checkpoints[group_id], closure, checkpoint_payloads)
        for reference in native_inputs.get(group_id, ()):
            input_root = reference.root
            try:
                (identity,) = closure.message_identities(input_root.store_key, input_root.slices)
                _, (message,) = decode_model_message_payloads((checkpoint_payloads[(input_root.store_key, identity)],))
                if (not isinstance(message, ModelRequest) or len(message.parts) != 1
                        or not isinstance(message.parts[0], UserPromptPart)
                        or not isinstance(message.parts[0].content, str)):
                    raise ValueError("Graph input does not reference a singleton scalar prompt")
            except (KeyError, TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "native_graph_input_is_not_singleton_scalar_prompt",
                    },
                ) from error
        for transcript_root, output_ref in structured_turns.get(group_id, ()):
            try:
                _, messages = decode_model_message_payloads(tuple(
                    checkpoint_payloads[(transcript_root.store_key, identity)]
                    for identity in closure.message_identities(transcript_root.store_key, transcript_root.slices)
                ))
                canonical_structured_output(messages, output_ref)
            except (KeyError, TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "structured_turn_output_does_not_match_transcript",
                    },
                ) from error

    semantic_domains = {}
    binding_contents = {key: content for closure in archive_closures.values()
                        for key, content in closure.binding_contents().items()}
    pending_owners = {}
    for domain_name in sorted(raw_domains, key=lambda name: (name != PersistenceDomain.CHECKPOINT.value, str(name))):
        raw_domain = raw_domains[domain_name]
        try:
            domain = PersistenceDomain(domain_name)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_domain_discriminator_invalid"},
            ) from error
        expected_domain_fields = {
            "records",
            "facts",
            "operations",
            "sequences",
        }
        if (
            not isinstance(raw_domain, Mapping)
            or set(raw_domain) != expected_domain_fields
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_domain_fields_invalid"},
            )
        raw_records = raw_domain["records"]
        raw_facts = raw_domain["facts"]
        raw_operations = raw_domain["operations"]
        raw_sequences = raw_domain["sequences"]
        if not all(
            isinstance(value, list)
            for value in (
                raw_records,
                raw_facts,
                raw_operations,
                raw_sequences,
            )
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_domain_sections_not_lists"},
            )
        entry_count += sum(
            len(value)
            for value in (
                raw_records,
                raw_facts,
                raw_operations,
                raw_sequences,
            )
        )
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

        records = tuple(decode_record(value) for value in raw_records)
        semantic_records = tuple(expand_snapshot_capture(expand_snapshot_execution_content(
            _expand_run_reference(_expand_snapshot_native_content(record,
                {group: (entry["sequences"], entry["messages"]) for group, entry in native_entries.items()},
                native_encoded_payloads, namespace=namespace, tenant_id=tenant_id,
                event_backups=native_checkpoints), run_registrations, domain), binding_contents,
            namespace=namespace, tenant_id=tenant_id,
            operations=pending_operation_values(record, pending_owners, namespace=namespace, tenant_id=tenant_id)), binding_contents,
            namespace=namespace, tenant_id=tenant_id) for record in records)
        semantic_records = tuple(expand_tool_content(record, binding_contents,
            content_scope=archive_content_scope(namespace, tenant_id)) for record in semantic_records)
        if domain is PersistenceDomain.CHECKPOINT:
            pending_owners.update({record.key: record for record in semantic_records if record.kind == "tool_operation"})
        semantic_domains[domain] = semantic_records
        facts = tuple(decode_fact(value) for value in raw_facts)
        operations = tuple(decode_operation(value) for value in raw_operations)
        sequences = _decode_snapshot_sequences(raw_sequences)
        validate_snapshot_domain(
            namespace=namespace,
            tenant_id=tenant_id,
            domain=domain,
            records=semantic_records,
            facts=facts,
            operations=operations,
            sequences=sequences,
        )
        for value in (*records, *facts, *operations):
            projected = (capture_retention_value(value) if isinstance(value, StoredRecord)
                         and value.kind in CAPTURE_RECORD_KINDS else dict(value.data))
            _mark_archive_value(archive_closures, projected)
            for reference in iter_native_event_references(projected):
                _validate_native_partition(reference.store_key, namespace, tenant_id)
                if reference.group_id not in native_checkpoints:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "record_native_reference_missing_checkpoint_group",
                        },
                    )
                required_checkpoint_groups.add(reference.group_id)
            for native_root in iter_native_message_roots(projected):
                _validate_native_partition(native_root.store_key, namespace, tenant_id)
                closure = native_closures.get(native_root.group_id)
                if closure is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "execution_native_reference_missing_archive_closure",
                        },
                    )
                closure.mark(native_root.store_key, native_root.slices)
        decoded_domains[domain] = (
            records,
            facts,
            operations,
            sequences,
        )
        for record in semantic_records:
            if record.kind == "execution":
                from .contracts import ExecutionRecord
                execution = _decode_enveloped_domain(record.data, ExecutionRecord)
                from ..agent import AgentBindingContract
                if isinstance(execution.binding, AgentBindingContract) and execution.restart_checkpoints:
                    source = execution.native_step_source
                    if (source is None or source.group_id not in native_checkpoints
                            or source.store_key != native_checkpoints[source.group_id].store_key):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "storage_snapshot",
                                "reason": "runtime_binding_source_is_missing_or_wrong_partition",
                            },
                        )
                    required_checkpoint_groups.add(source.group_id)
        live_records = tuple(capture_retention_value(record) if record.kind in CAPTURE_RECORD_KINDS else
                             encode_record(record) if record.kind in {"execution", "tool_operation"} else encoded
                             for encoded, record in zip(raw_records, semantic_records) if record.kind != "evaluation_cleanup")
        for encoded in (*live_records, *raw_facts, *raw_operations):
            for source_domain, reference in iter_runtime_object_refs(
                encoded,
                default_domain=domain,
            ):
                expected_objects.add(
                    (
                        source_domain.value,
                        reference.key,
                        reference.digest,
                        reference.size,
                    )
                )

    validate_snapshot_references(
        semantic_domains,
        {domain: facts for domain, (_records, facts, _operations, _sequences) in decoded_domains.items()},
    )
    capture_state_closure(tuple(record for records in semantic_domains.values() for record in records),
        values=tuple(dict(value.data) for _records, facts, operations, _sequences in decoded_domains.values()
                     for value in (*facts, *operations)),
        namespace=namespace, tenant_id=tenant_id, require_bindings=True)
    if required_checkpoint_groups != set(native_checkpoints):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_group_closure_mismatch"},
        )
    referenced_runs = {reference.run_id
                       for domain, (records, _, _, _) in decoded_domains.items() for record in records
                       if (reference := _snapshot_run_reference(record, domain)) is not None}
    referenced_runs.update(row["run_id"] for backup in native_checkpoints.values() for row in backup.runs)
    if referenced_runs != set(run_registrations):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "run_registration_reference_closure_mismatch"},
        )
    raw_projections = manifest.get("native_projections", [])
    if not isinstance(raw_projections, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_projections_not_list"},
        )
    native_record_projections, native_fact_projections = {}, {}
    seen_projection_groups = set()
    _trace_records, trace_events, _trace_operations, _trace_sequences = decoded_domains.get(
        PersistenceDomain.TRACE, ((), (), (), {}))
    trace_facts = {(value.stream_key, value.sequence): value for value in trace_events}
    for entry in raw_projections:
        if (not isinstance(entry, dict) or set(entry) != {"group_id", "records", "facts"}
                or entry["group_id"] not in native_checkpoints or entry["group_id"] in seen_projection_groups
                or entry["records"] != [] or not isinstance(entry["facts"], list)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "native_projection_group_fields_or_identity_invalid",
                },
            )
        seen_projection_groups.add(entry["group_id"])
        validator = NativeBackupProjections(native_checkpoints[entry["group_id"]], namespace=namespace, tenant_id=tenant_id)
        entry_count += len(entry["records"]) + len(entry["facts"])
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        for encoded in entry["facts"]:
            raw = decode_fact(encoded)
            key = raw.stream_key, raw.sequence
            visible = trace_facts.get(key)
            if (visible is None or key in native_fact_projections
                    or validator.validate(visible, raw.data) != raw):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "native_fact_projection_missing_duplicate_or_mismatched",
                    },
                )
            native_fact_projections[key] = raw
    pending_objects = list(expected_objects)
    while pending_objects:
        identity = pending_objects.pop()
        decoded = decoded_by_identity.get(identity)
        if decoded is None:
            continue
        domain, source, content_ref = decoded
        if not source.key.startswith(
            (
                "v1/asset-snapshot/",
            )
        ):
            continue
        dependency_payload = await read_object(
            object_store,
            content_ref.key,
            expected_digest=content_ref.digest,
            expected_size=content_ref.size,
        )
        for nested_domain, nested in iter_runtime_object_dependencies(
            source,
            dependency_payload,
            default_domain=domain,
        ):
            nested_identity = (
                nested_domain.value,
                nested.key,
                nested.digest,
                nested.size,
            )
            if nested_identity not in expected_objects:
                expected_objects.add(nested_identity)
                pending_objects.append(nested_identity)

    ordinary_binding_payloads = {}
    for scope, closure in archive_closures.items():
        if not closure.has_roots or closure.unreachable_records:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "archive_closure_contains_unreachable_records_or_has_no_roots",
                },
            )
        domain = archive_domains[scope]
        for record in closure.retained_records:
            if record.kind != "archive_content":
                continue
            content = ContentRecord.from_record(record)
            async def resolve(reference: ObjectRef) -> bytes:
                identity = domain.value, reference.key, reference.digest, reference.size
                expected_objects.add(identity)
                decoded = decoded_by_identity.get(identity)
                if decoded is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "retained_archive_attachment_not_in_object_catalog",
                        },
                    )
                content_ref = decoded[2]
                return await read_object(object_store, content_ref.key, expected_digest=content_ref.digest, expected_size=content_ref.size)
            encoded = await _read_content_payload(content, resolve)
            _validate_archive_content(content, encoded)
            if scope == ordinary_binding_archive and content.identity in ordinary_bindings:
                from .codec import decode_agent_binding_content

                raw = decode_payload_bytes(encoded, codec=content.compression,
                                           raw_digest=content.raw_digest, raw_size=content.raw_size)
                ordinary_binding_payloads[content.identity] = decode_agent_binding_content(raw).to_payload()

    if ordinary_sessions is not None:
        from ._archive import archive_content_identity

        for row in ordinary_sessions["turns"]:
            identity = archive_content_identity("execution-binding", row["binding_key"].hex())
            binding = ordinary_binding_payloads.get(identity)
            if binding is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "storage_snapshot", "reason": "ordinary_session_turn_binding_missing"},
                )
            request = {**row["request_json"], "binding": binding}
            frontier = request.pop("instruction_frontier", None)
            if len(canonical_json_bytes(request)) + max(
                len(canonical_json_bytes(row["result_json"])),
                0 if frontier is None else len(canonical_json_bytes(frontier)),
            ) > 64 * 1024:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "ordinary_session_turn_exceeds_row_payload_limits",
                    },
                )

    for group_id, entry in native_entries.items():
        closure = native_closures[group_id]
        sequence_keys = [(row["store_key"], row["sha256"]) for row in entry["sequences"]]
        message_keys = [(row["store_key"], row["sha256"]) for row in entry["messages"]]
        if (len(sequence_keys) != len(set(sequence_keys)) or len(message_keys) != len(set(message_keys))
                or set(sequence_keys) != closure.retained_sequences or set(message_keys) != closure.retained_messages):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "retained_native_messages_or_sequences_missing_or_duplicate",
                },
            )

    async def read_capture_attachment(reference: ObjectRef) -> bytes:
        identity = PersistenceDomain.TASK.value, reference.key, reference.digest, reference.size
        decoded = decoded_by_identity.get(identity)
        if decoded is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "native_capture_attachment_not_in_object_catalog",
                },
            )
        _domain, _source, content = decoded
        return await read_object(object_store, content.key, expected_digest=content.digest, expected_size=content.size)

    for record in semantic_domains.get(PersistenceDomain.TASK, ()):
        if record.kind == "input_capture":
            await restore_capture_value(record, read_object=read_capture_attachment)

    if actual_objects != expected_objects:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "storage_snapshot",
                "reason": "snapshot_object_catalog_does_not_match_dependencies",
            },
        )

    target = Path(root).expanduser().resolve(strict=False)
    if target.exists() and any(target.iterdir()):
        raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
    async with open_target(target, namespace, tenant_id) as resources:
        if ordinary_sessions is not None and (
            resources.namespace != namespace or resources.tenant_id != tenant_id or resources.read_only
            or not isinstance(resources.stores.get(PersistenceDomain.CONVERSATION), SqlStateStore)
        ):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        execution_store = resources.stores.get(PersistenceDomain.EXECUTION)
        conversation_store = resources.stores.get(PersistenceDomain.CONVERSATION)
        if waiting_checkpoint_group is not None:
            checkpoint_store = resources.stores.get(PersistenceDomain.CHECKPOINT)
            if (not isinstance(checkpoint_store, SqlStateStore)
                    or checkpoint_store.storage_group is not conversation_store.storage_group):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        if paired_split is not None:
            if not resources._paired_split_snapshot_ready:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Paired split Step restore is not active")
            checkpoint_store = resources.stores.get(PersistenceDomain.CHECKPOINT)
            if (not isinstance(execution_store, SqlStateStore) or not isinstance(checkpoint_store, SqlStateStore)
                    or execution_store.storage_group is not checkpoint_store.storage_group
                    or execution_store.storage_group is conversation_store.storage_group
                    or not {PersistenceDomain.EXECUTION, PersistenceDomain.CHECKPOINT,
                            PersistenceDomain.CONVERSATION}.issubset(decoded_domains)):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Split Step source and Conversation must retain their mapped stores")
            # Native refs seen in Trace/custom owners cannot remap this split
            # source into a third physical archive.
            source_group = execution_store.storage_group
            for domain, values in decoded_domains.items():
                if resources.stores[domain].storage_group is source_group:
                    continue
                records, facts, operations, _sequences = values
                for row in (*records, *facts, *operations):
                    if any(ref.group_id == paired_split.source_group
                           for ref in (*iter_native_message_roots(row.data), *iter_native_event_references(row.data))):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Split Step source cannot be copied to another archive")
        participants = (*resources.stores.values(), *(resources.capability_stores or {}).values())
        coowned = type(execution_store) is SqlStateStore and all(
            type(store) is SqlStateStore and store.storage_group is execution_store.storage_group
            for store in participants
        )
        split_sessions = any(
            record.kind == "turn_admission" and record.data.get("split_session") is True
            for record in decoded_domains.get(PersistenceDomain.EXECUTION, ((), (), (), ()))[0]
        )
        if split_sessions and (type(execution_store) is not SqlStateStore or coowned):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Split session occupancy requires independent storage participants")
        pending_references = any(pending_operation_reference(payload) is not None
            for record in decoded_domains.get(PersistenceDomain.EXECUTION, ((), (), (), ()))[0]
            if record.kind == "execution"
            for _, payload in execution_payload_slots(decode_envelope(record.data).value["payload"]))
        if pending_references:
            from .state import StateContentDependencies
            execution_store = resources.stores.get(PersistenceDomain.EXECUTION)
            checkpoint_store = resources.stores.get(PersistenceDomain.CHECKPOINT)
            if (execution_store is None or checkpoint_store is None
                    or execution_store.storage_group is not checkpoint_store.storage_group):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED,
                              "Execution and checkpoint must retain their shared transaction group")
            if execution_store is not checkpoint_store:
                if not isinstance(execution_store, StateContentDependencies):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED,
                                  "Split content owners require explicit dependency support")
                execution_store.bind_content_dependency(checkpoint_store)
        if run_registrations:
            if resources.run_registrations is None:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            for registration in run_registrations.values():
                await resources.run_registrations.publish(registration)
        if any(domain not in resources.object_stores and not source.key.startswith("v1/archive/")
               for domain, source, _ in decoded_objects):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        for domain, source, content_ref in decoded_objects:
            if source.key.startswith("v1/archive/"):
                continue
            destination = resources.object_stores[domain]
            current = await destination.stat(source.key)
            if current is not None:
                if current.digest != source.digest or current.size != source.size:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            else:
                await destination.put(
                    source.key,
                    object_store.open(content_ref.key),
                    expected_size=source.size,
                    expected_digest=source.digest,
                )

        restored_native_backups = {}
        domain_items = tuple(decoded_domains.items())
        split_source_restored = None
        if paired_split is not None:
            order = {PersistenceDomain.EXECUTION: 0, PersistenceDomain.CHECKPOINT: 1}
            domain_items = tuple(sorted(domain_items, key=lambda item: order.get(item[0], 2)))
        for domain, values in domain_items:
            records, facts, operations, sequences = values
            referenced_scopes = set()
            reference_values = tuple(capture_retention_value(value) if value.kind in CAPTURE_RECORD_KINDS else value.data
                                     for value in records) + tuple(value.data for value in (*facts, *operations))
            for value in reference_values:
                referenced_scopes.update(root.scope_id for root in iter_archive_roots(value))
                referenced_scopes.update(scope for scope, _, _ in iter_archive_content_refs(value))
            domain_native_roots = tuple(root for value in reference_values
                                        for root in iter_native_message_roots(value))
            if domain is PersistenceDomain.CONVERSATION:
                domain_native_roots += local_ordinary_roots
                if ordinary_binding_archive is not None:
                    referenced_scopes.add(ordinary_binding_archive)
            elif domain is PersistenceDomain.EXECUTION and paired_split is not None:
                domain_native_roots += paired_split.roots
            event_groups = {ref.group_id for value in reference_values for ref in iter_native_event_references(value)}
            domain_checkpoints = {
                key: backup for key, backup in native_checkpoints.items()
                if native_entries[key]["domain"] == domain.value or key in event_groups
                or (domain is PersistenceDomain.CONVERSATION and key == waiting_checkpoint_group)
            }
            domain_native_roots += tuple(root for group_id, backup in domain_checkpoints.items()
                                         for root in backup.message_roots(group_id))
            native_groups = {root.group_id for root in domain_native_roots} | set(domain_checkpoints)
            scope_mapping = {}
            archive_records: dict[bytes, StoredRecord] = {}
            archive_store = None
            if referenced_scopes or native_groups:
                group = resources.stores[domain].storage_group
                if not isinstance(group, StateStorageGroup):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                target_scope, archive_store = await group.open_archive(create=True)
                native_mapping = {source_group: target_scope for source_group in native_groups}
                for source_scope in referenced_scopes:
                    scope_mapping[source_scope] = target_scope
                    for record in archive_closures[source_scope].retained_records:
                        imported = record
                        if record.kind == "archive_content":
                            content = ContentRecord.from_record(record)
                            rewritten = {}
                            for reference in content.object_refs():
                                prefix = f"v1/archive/{source_scope}/"
                                if not reference.key.startswith(prefix):
                                    raise AIError(
                                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                                        safe_details={
                                            "phase": "storage_snapshot",
                                            "reason": "archive_content_has_wrong_key_prefix",
                                        },
                                    )
                                key = f"v1/archive/{target_scope}/" + reference.key[len(prefix):]
                                source_domain = archive_domains[source_scope]
                                content_ref = decoded_by_identity[(source_domain.value, reference.key, reference.digest, reference.size)][2]
                                destination = resources.archive_object_store(domain)
                                current = await destination.stat(key)
                                if current is None:
                                    await destination.put(key, object_store.open(content_ref.key),
                                                          expected_size=reference.size, expected_digest=reference.digest)
                                elif current.digest != reference.digest or current.size != reference.size:
                                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                                rewritten[reference] = ObjectRef(reference.store_id, key, reference.digest, reference.size)
                            if rewritten:
                                content = replace(content, payload=content.payload.map_object_refs(rewritten.__getitem__))
                                imported = replace(record, data=content.to_json())
                        previous = archive_records.get(imported.key)
                        if previous is not None and previous != imported:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "duplicate_imported_archive_owner_data_mismatch",
                                },
                            )
                        archive_records[imported.key] = imported
            native_rows = []
            for source_group in native_groups:
                entry = native_entries[source_group]
                domain_closure = NativeMessageClosure(entry["sequences"])
                for native_root in domain_native_roots:
                    if native_root.group_id == source_group:
                        domain_closure.mark(native_root.store_key, native_root.slices)
                message_rows = []
                for row in entry["messages"]:
                    if (row["store_key"], row["sha256"]) not in domain_closure.retained_messages:
                        continue
                    content = validate_native_message_content(row, group_id=source_group)
                    rewritten = {}
                    for reference in content.object_refs():
                        prefix = f"v1/archive/{source_group}/"
                        if not reference.key.startswith(prefix):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "runtime_object_has_unexpected_key_prefix",
                                },
                            )
                        key = f"v1/archive/{target_scope}/" + reference.key[len(prefix):]
                        content_ref = decoded_by_identity[(entry["domain"], reference.key, reference.digest, reference.size)][2]
                        destination = resources.archive_object_store(domain)
                        await destination.put(key, object_store.open(content_ref.key),
                                              expected_size=reference.size, expected_digest=reference.digest)
                        rewritten[reference] = ObjectRef(reference.store_id, key, reference.digest, reference.size)
                    if rewritten:
                        content = replace(content, payload=content.payload.map_object_refs(rewritten.__getitem__))
                    message_rows.append({**row, **content.to_native_values()})
                sequence_rows = [row for row in entry["sequences"]
                                 if (row["store_key"], row["sha256"]) in domain_closure.retained_sequences]
                native_rows.append((sequence_rows, message_rows))
            # Native receipt projections keep their original file-owner
            # descriptors independently of the Step message's attachments.
            for raw_value in reference_values:
                for source_domain, reference in iter_runtime_object_refs(raw_value, default_domain=domain):
                    if not reference.key.startswith("v1/archive/"):
                        continue
                    parts = reference.key[len("v1/archive/"):].split("/", 1)
                    mapping = {**scope_mapping, **(native_mapping if native_groups else {})}
                    if len(parts) != 2 or parts[0] not in mapping:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "storage_snapshot",
                                "reason": "snapshot_archive_reference_has_no_destination_group",
                            },
                        )
                    key = f"v1/archive/{mapping[parts[0]]}/{parts[1]}"
                    content_ref = decoded_by_identity[(source_domain.value, reference.key, reference.digest, reference.size)][2]
                    destination = resources.archive_object_store(source_domain)
                    current = await destination.stat(key)
                    if current is None:
                        await destination.put(key, object_store.open(content_ref.key),
                                              expected_size=reference.size, expected_digest=reference.digest)
                    elif (current.digest, current.size) != (reference.digest, reference.size):
                        raise AIError(ErrorCode.STORAGE_CONFLICT)

            def rekey(value: JsonValue) -> JsonValue:
                return rekey_native_step_sources(
                    rekey_native_event_references(
                        rekey_native_message_roots(rekey_archive_roots(dict(value) if isinstance(value, Mapping) else value, scope_mapping),
                                                  {**scope_mapping, **(native_mapping if native_groups else {})}),
                        native_mapping if native_groups else {}),
                    native_mapping if native_groups else {})
            semantic_events = {(value.stream_key, value.sequence): value for value in facts if value.kind == "step_event"}
            if domain is PersistenceDomain.TRACE:
                records = tuple(native_record_projections.get(value.key, value) for value in records)
                facts = tuple(native_fact_projections.get((value.stream_key, value.sequence), value) for value in facts)
            records = tuple(map_capture_references(value, rekey) if value.kind in CAPTURE_RECORD_KINDS
                            else replace(value, data=rekey(value.data)) for value in records)
            facts = tuple(replace(value, data=rekey(value.data)) for value in facts)
            operations = tuple(replace(value, data=rekey(value.data)) for value in operations)

            native_restore = None
            if domain_checkpoints:
                resolver = resources.checkpoint_backup_source
                if resolver is None:
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                backup = next(iter(domain_checkpoints.values()))
                native_restore = await resolver(NativeStepSource(target_scope, backup.store_key))

            async def publish(transaction: StateTransaction) -> None:
                if archive_store is not None:
                    async def retain(archive_tx: StateTransaction) -> None:
                        existing = await archive_tx.get_records(tuple(archive_records))
                        missing = []
                        for key, record in archive_records.items():
                            if key not in existing:
                                missing.append(record)
                            elif existing[key].data != record.data or existing[key].kind != record.kind:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={
                                        "phase": "storage_snapshot",
                                        "reason": "retained_record_already_exists_with_different_data_or_kind",
                                    },
                                )
                        if missing:
                            await archive_tx.insert_records(missing)
                    await archive_store.mutate(retain)
                if native_rows:
                    store = resources.stores[domain]
                    if not isinstance(store, SqlStateStore) or not isinstance(transaction, SqlStateTransaction):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    await _insert_native_messages(transaction, store, native_rows)
                if domain_checkpoints:
                    from ._step_store import SqlStepStore
                    store = resources.stores[domain]
                    if not isinstance(store, SqlStateStore) or not isinstance(transaction, SqlStateTransaction):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    for backup in domain_checkpoints.values():
                        previous_backup = restored_native_backups.get((target_scope, backup.store_key))
                        if previous_backup is not None and previous_backup != backup:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "checkpoint_destination_receives_conflicting_backups",
                                },
                            )
                        if previous_backup is None:
                            await transaction.run_sql(store.context, lambda session: native_restore.restore_backup(session, backup))
                    if paired_split is not None and domain is PersistenceDomain.EXECUTION:
                        await transaction.run_sql(store.context, lambda session: paired_split.install_source(
                            session, store.storage_group.metadata.tables["ai_step_runs"], target_group=target_scope,
                        ))
                state_facts = facts
                store = resources.stores[domain]
                if domain is PersistenceDomain.TRACE and isinstance(store, SqlStateStore):
                    from ._trace_event_store import SqlTraceEventStore
                    from ._step_contracts import StepEvent
                    trace_events = SqlTraceEventStore(store, namespace=resources.namespace, tenant_id=resources.tenant_id)
                    rows = tuple(trace_events.row_values(value, _decode_enveloped_domain(
                        semantic_events[(value.stream_key, value.sequence)].data, StepEvent))
                        for value in facts if value.kind == "step_event")
                    await trace_events.restore(transaction, rows)
                    state_facts = tuple(value for value in facts if value.kind != "step_event")
                state_records = records
                if (domain is PersistenceDomain.EXECUTION and isinstance(store, SqlStateStore)
                        and any(row.kind in GENERIC_TURN_SNAPSHOT_KINDS
                                and row.data.get("scope") == RUNTIME_TURN_SCOPE for row in records)):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Pre-release turn coordination snapshot layout")
                if domain is PersistenceDomain.EXECUTION and any(row.kind in TURN_SNAPSHOT_KINDS for row in records):
                    if not isinstance(store, SqlStateStore) or not isinstance(transaction, SqlStateTransaction):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    _require_turn_snapshot_partition(store, namespace=resources.namespace, tenant_id=resources.tenant_id)
                    receipts = decode_turn_snapshot(
                        records, namespace=resources.namespace, tenant_id=resources.tenant_id,
                    )
                    # Snapshot transfers ownership evidence, never a live producer.
                    expired_at = datetime(1970, 1, 1, tzinfo=timezone.utc)

                    async def restore_turn_rows(session) -> None:
                        from hashlib import sha256
                        from sqlalchemy import select, update
                        from ..storage import TurnScopeIdentity
                        from ._execution_authority import ExecutionAuthority
                        from ._turn_sql import turn_session_identity

                        metadata = store.storage_group.metadata
                        control = metadata.tables["ai_execution_records"]
                        scope = TurnScopeIdentity(resources.namespace, resources.tenant_id, RUNTIME_TURN_SCOPE)
                        for admission in receipts:
                            execution_id = admission["execution_id"].decode("utf-8")
                            address = turn_session_identity(admission["session_kind"], admission["session_key"])
                            token = admission["turn_token"]
                            expiry = admission["turn_expiry"]
                            if token is not None:
                                expiry = min(expiry, expired_at)
                            # The helper builds the same owner shell address;
                            # a parked/archived row is written with no token.
                            token_for_shell = admission["turn_receipt"]["receipt_id"] if token is None else token.decode("ascii")
                            authority = ExecutionAuthority(scope, execution_id, address, token_for_shell, admission["turn_fence"])
                            identity = (control.c.store_key == store.store_key, control.c.key == authority.key)
                            owner = (await session.execute(select(control.c.kind, control.c.turn_token, control.c.turn_receipt)
                                                           .where(*identity))).one_or_none()
                            unoccupied = unoccupied_turn_route(sha256(authority.key).hexdigest())
                            values = dict(
                                turn_slot_kind=admission["session_kind"], turn_slot_key=admission["session_key"],
                                turn_token=token, turn_fence=admission["turn_fence"], turn_expiry=expiry,
                                turn_revision=admission["turn_revision"],
                                turn_request_route=admission["turn_request_route"] or unoccupied,
                                turn_receipt=admission["turn_receipt"],
                                turn_occupied_route=admission["turn_occupied_route"] or unoccupied,
                            )
                            if owner is None and admission["owner_kind"] == "execution_shell":
                                await session.execute(control.insert().values(
                                    {**authority.shell_values(store_key=store.store_key, expiry=expiry), **values},
                                ))
                            elif (owner is not None and owner.kind == admission["owner_kind"]
                                  and owner.turn_token is None and owner.turn_receipt is None):
                                await session.execute(update(control).where(*identity).values(**values))
                            else:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={
                                        "phase": "storage_snapshot",
                                        "reason": "restore_turn_slot_owner_missing_conflicting_or_claimed",
                                    },
                                )
                    state_records = tuple(row for row in records if row.kind not in TURN_SNAPSHOT_KINDS)
                else:
                    restore_turn_rows = None
                await _insert_snapshot_values(transaction, state_records, state_facts, operations, sequences)
                if restore_turn_rows is not None:
                    await transaction.run_sql(store.context, restore_turn_rows)
                if domain is PersistenceDomain.CONVERSATION and ordinary_sessions is not None:
                    ordinary_destinations = dict(native_mapping) if native_groups else {}
                    if paired_split is not None:
                        if split_source_restored is None:
                            raise AIError(
                                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                                safe_details={"phase": "snapshot_restore", "reason": "split_source_not_restored"},
                            )
                        ordinary_destinations[paired_split.source_group] = split_source_restored
                    await restore_ordinary_snapshot(
                        store, transaction, namespace=resources.namespace, tenant_id=resources.tenant_id,
                        rows=rekey_ordinary_messages(ordinary_sessions, ordinary_destinations),
                    )
                if domain is PersistenceDomain.TRACE and not isinstance(store, SqlStateStore):
                    from ._model_interaction_store import ModelInteractionStateStepArchive
                    from ._step_contracts import AgentRunRecord, StepEvent
                    trace = ModelInteractionStateStepArchive(
                        store, object_store=resources.object_stores[domain],
                        namespace=resources.namespace, tenant_id=resources.tenant_id,
                        runtime_domain=PersistenceDomain.TRACE,
                    )
                    by_run = {}
                    for fact in facts:
                        if fact.kind == "step_event":
                            event = _decode_enveloped_domain(fact.data, StepEvent)
                            by_run.setdefault(event.agent_run_id, []).append((fact.sequence, event))
                    for run_id, events in by_run.items():
                        await trace.index_history_events_in_transaction(transaction, AgentRunRecord(run_id), events)

            try:
                await resources.stores[domain].mutate(publish)
                restored_native_backups.update({(target_scope, backup.store_key): backup for backup in domain_checkpoints.values()})
                if paired_split is not None and domain is PersistenceDomain.EXECUTION:
                    split_source_restored = target_scope
            finally:
                if native_rows and isinstance(resources.stores[domain], SqlStateStore):
                    from ._step_store import SqlStepStore
                    SqlStepStore.invalidate_context(resources.stores[domain].context)


def snapshot_manifest_usage(
    manifest: Mapping[str, object],
) -> tuple[int, int]:
    """Return entry count and bytes outside the serialized storage manifest.

    Native and per-execution binding decoded bytes supplement encoded bytes so
    exporters and restorers enforce the same hydration allowance.
    """
    domains = manifest.get("domains")
    objects = manifest.get("objects")
    if not isinstance(domains, Mapping) or not isinstance(objects, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_catalog_domains_or_objects_invalid"},
        )
    registrations = _decode_run_registrations(manifest.get("run_registrations", []))
    entries = len(objects) + len(registrations)
    object_bytes = 0
    for raw_domain in domains.values():
        if not isinstance(raw_domain, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_domain_not_object"},
            )
        for name in ("records", "facts", "operations", "sequences"):
            values = raw_domain.get(name)
            if not isinstance(values, list):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_domain_rows_not_list"},
                )
            entries += len(values)
    for name, fields in (("archives", ("records",)), ("native_messages", ("sequences", "messages")),
                         ("native_checkpoints", ("run_refs", "events", "snapshots")),
                         ("native_projections", ("records", "facts"))):
        groups = manifest.get(name, [])
        if not isinstance(groups, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_archive_groups_not_list"},
            )
        for group in groups:
            if not isinstance(group, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_archive_group_not_object"},
                )
            for field in fields:
                rows = group.get(field)
                if not isinstance(rows, list):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_archive_rows_not_list"},
                    )
                entries += len(rows)
    if "ordinary_sessions" in manifest:
        ordinary = manifest["ordinary_sessions"]
        if not isinstance(ordinary, Mapping) or set(ordinary) != {"sessions", "turns"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_ordinary_session_fields_invalid"},
            )
        for rows in ordinary.values():
            if not isinstance(rows, list):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "snapshot_usage_ordinary_session_rows_not_list",
                    },
                )
            entries += len(rows)
    for raw_object in objects:
        if not isinstance(raw_object, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_usage_object_entry_not_object"},
            )
        source = _object_ref_from_payload(raw_object.get("source"))
        content = _object_ref_from_payload(raw_object.get("content"))
        if source.digest != content.digest or source.size != content.size:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "snapshot_object_source_and_target_size_or_digest_differ",
                },
            )
        object_bytes += content.size
    for group in manifest.get("native_messages", []):
        for row in group["messages"]:
            try:
                content = ContentRecord.from_native_row(decode_native_message_row(row))
            except (KeyError, TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "snapshot_usage_native_message_content_invalid",
                    },
                ) from error
            object_bytes += content.raw_size
    binding_contents = {}
    for group in manifest.get("archives", []):
        records = tuple(decode_record(row) for row in group["records"]
                        if isinstance(row, Mapping) and row.get("kind") == "archive_content"
                        and isinstance(row.get("data"), Mapping)
                        and row["data"].get("codec") in {"execution-binding", "runtime-policy", "task-graph-binding", "execution-payload", "tool-operation-payload"})
        if records:
            scope = group.get("scope_id")
            if not isinstance(scope, str) or not scope:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "snapshot_usage_ordinary_binding_scope_missing",
                    },
                )
            binding_contents.update(ArchiveClosure(scope, records).binding_contents())
    for raw_domain in domains.values():
        for row in raw_domain["records"]:
            if isinstance(row, Mapping) and row.get("kind") in {"execution", "task_graph_binding_capture", "tool_operation"}:
                record = decode_record(row)
                object_bytes += snapshot_execution_content_size(record, binding_contents) + snapshot_capture_size(record, binding_contents) + tool_content_size(record, binding_contents)
    return entries, object_bytes


def snapshot_manifest_identity(manifest: Mapping[str, object]) -> str:
    """Compare portable state independently of relocated group/object addresses."""
    archives = manifest.get("archives", [])
    native = manifest.get("native_messages", [])
    domains = manifest.get("domains")
    objects = manifest.get("objects")
    if (not isinstance(archives, list) or not isinstance(native, list)
            or not isinstance(domains, Mapping) or not isinstance(objects, list)):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_identity_catalog_shape_invalid"},
        )
    neutral = "0" * 32
    groups = {}
    for entry in archives:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("scope_id"), str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_identity_archive_scope_invalid"},
            )
        groups[entry["scope_id"]] = neutral
    for entry in native:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("group_id"), str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_identity_native_group_invalid"},
            )
        groups[entry["group_id"]] = neutral

    def reference(value: object) -> dict[str, object]:
        ref = _object_ref_from_payload(value)
        key = ref.key
        if key.startswith("v1/archive/"):
            parts = key[len("v1/archive/"):].rsplit("/", 2)
            if len(parts) != 3 or parts[0] not in groups:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "snapshot_identity_archive_reference_group_missing",
                    },
                )
            key = f"v1/archive/{neutral}/{parts[1]}/{parts[2]}"
        return dict(_object_ref_payload(replace(ref, key=key)))

    def content(parsed: ContentRecord) -> dict[str, object]:
        if parsed.payload is not None:
            parsed = replace(parsed, payload=parsed.payload.map_object_refs(
                lambda ref: _object_ref_from_payload(reference(_object_ref_payload(ref)))))
        return parsed.to_json()

    def ordered_unique(values: list[object]) -> list[object]:
        unique = {canonical_json_bytes(value): value for value in values}
        return [unique[key] for key in sorted(unique)]

    archive_records = []
    nonnative_objects = set()
    for domain_name, values in domains.items():
        try:
            domain = PersistenceDomain(domain_name)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "snapshot_identity_record_reference_decode_failed",
                },
            ) from error
        reference_values = {**values, "records": [capture_retention_value(decode_record(row))
                            if row.get("kind") in CAPTURE_RECORD_KINDS else row for row in values["records"]]}
        for _, ref in iter_runtime_object_refs(reference_values, default_domain=domain):
            nonnative_objects.add((ref.key, ref.digest, ref.size))
    for entry in archives:
        rows = entry.get("records")
        if not isinstance(rows, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_identity_native_rows_not_list"},
            )
        for row in rows:
            record = decode_record(row)
            if record.kind == "archive_content":
                parsed = ContentRecord.from_record(record)
                for ref in parsed.object_refs():
                    nonnative_objects.add((ref.key, ref.digest, ref.size))
                record = replace(record, data=content(parsed), payload_bytes=None)
            archive_records.append(encode_record(record))
    native_sequences = []
    native_messages = {}
    native_objects = set()
    for entry in native:
        validate_snapshot_native_rows(entry.get("sequences"), entry.get("messages"))
        rows = [decode_native_message_row(row) for row in entry["messages"]]
        native_sequences.extend(entry["sequences"])
        for row in rows:
            parsed = validate_native_message_content(row, group_id=entry["group_id"])
            # Raw bytes, not compression or transport location, define message
            # identity. Export/restore verify object bytes before this comparison;
            # the shared validator also verifies inline bytes here.
            body = {"codec": parsed.codec, "raw_digest": parsed.raw_digest, "raw_size": parsed.raw_size}
            key = row["store_key"], row["sha256"]
            message = {"store_key": encode_native_store_key(key[0]), "sha256": key[1], "message": body}
            if key in native_messages and native_messages[key] != message:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "snapshot_identity_duplicate_message_size_or_digest_disagrees",
                    },
                )
            native_messages[key] = message
            for ref in parsed.object_refs():
                native_objects.add((ref.key, ref.digest, ref.size))
    normalized_objects = []
    for raw in objects:
        if not isinstance(raw, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_identity_object_entry_not_object"},
            )
        source = reference(raw.get("source"))
        target = _object_ref_from_payload(raw.get("content"))
        if (source["digest"], source["size"]) != (target.digest, target.size):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "snapshot_object_source_and_target_size_or_digest_differ",
                },
            )
        original = _object_ref_from_payload(raw.get("source"))
        identity = original.key, original.digest, original.size
        if identity in native_objects and identity not in nonnative_objects:
            continue
        normalized_objects.append({
            "domain": "archive" if source["key"].startswith("v1/archive/") else raw.get("domain"),
            "source": source,
        })
    def normalize(value: JsonValue) -> JsonValue:
        return rekey_native_step_sources(rekey_native_event_references(
            rekey_native_message_roots(rekey_archive_roots(value, groups), groups), groups), groups)

    normalized_domains = {name: {**normalize({key: value for key, value in values.items() if key != "records"}),
        "records": [encode_record(map_capture_references(decode_record(row), normalize))
                    if row.get("kind") in CAPTURE_RECORD_KINDS else normalize(row) for row in values["records"]]}
        for name, values in domains.items()}
    run_registrations = _decode_run_registrations(manifest.get("run_registrations", []))
    checkpoint_values = []
    for entry in manifest.get("native_checkpoints", []):
        if not isinstance(entry, Mapping) or entry.get("group_id") not in groups:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "snapshot_identity_checkpoint_group_not_declared",
                },
            )
        backup = _decode_checkpoint_registration_refs(entry, run_registrations)
        checkpoint_values.append(backup.to_json())
    return canonical_sha256({
        "kind": manifest.get("kind"), "format_version": manifest.get("format_version"),
        "namespace": manifest.get("namespace"), "tenant_id": manifest.get("tenant_id"),
        "domains": normalized_domains,
        "run_registrations": ordered_unique([_run_json(run) for run in run_registrations.values()]),
        "archives": ordered_unique(archive_records),
        "native_checkpoints": ordered_unique(checkpoint_values),
        "native_projections": ordered_unique([
            {"records": entry["records"], "facts": entry["facts"]}
            for entry in manifest.get("native_projections", [])]),
        "native_sequences": ordered_unique(native_sequences),
        "native_messages": ordered_unique(list(native_messages.values())),
        "objects": ordered_unique(normalized_objects),
        **({"ordinary_sessions": {section: ordered_unique(rows)
                                  for section, rows in rekey_ordinary_messages(manifest["ordinary_sessions"], groups).items()}}
           if "ordinary_sessions" in manifest else {}),
    })


_RUN_REGISTRATION_ADAPTER = TypeAdapter(RunRecord)


def _run_json(run: RunRecord) -> dict[str, object]:
    return json.loads(_RUN_REGISTRATION_ADAPTER.dump_json(run))


def _retain_run_registration(values: dict[str, RunRecord], run: RunRecord) -> None:
    previous = values.get(run.run_id)
    if previous is not None and previous != run:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "duplicate_run_registration_has_different_data"},
        )
    values[run.run_id] = run


def _decode_run_registrations(raw: object) -> dict[str, RunRecord]:
    if not isinstance(raw, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "run_registrations_not_list"},
        )
    result = {}
    try:
        for value in raw:
            run = _RUN_REGISTRATION_ADAPTER.validate_python(value)
            if run.run_id in result or _run_json(run) != value:
                raise ValueError("duplicate or noncanonical run registration")
            result[run.run_id] = run
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "run_registration_decode_failed"},
        ) from error
    return result


def _run_from_native_row(row: Mapping[str, object]) -> RunRecord:
    try:
        return _RUN_REGISTRATION_ADAPTER.validate_python(dict(row, metadata=json.loads(row["metadata"])))
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_run_row_decode_failed"},
        ) from error


def _trace_owned_run(record: StoredRecord) -> AgentRunRecord:
    run = _decode_step_envelope(record.data)
    if not isinstance(run, AgentRunRecord):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "registration_target_is_not_agent_run"},
        )
    return run


def _snapshot_run_reference(record: StoredRecord, domain: PersistenceDomain) -> RunRegistrationReference | None:
    if record.kind != "agent_run":
        return None
    if domain is PersistenceDomain.TRACE and not is_native_run_reference(record.data):
        _trace_owned_run(record)
        return None
    return RunRegistrationReference.from_data(record.data)


def _trace_run_id(record: StoredRecord) -> str:
    if is_native_run_reference(record.data):
        return RunRegistrationReference.from_data(record.data).run_id
    return _trace_owned_run(record).agent_run_id


def _expand_run_reference(
    record: StoredRecord, runs: Mapping[str, RunRecord], domain: PersistenceDomain,
) -> StoredRecord:
    reference = _snapshot_run_reference(record, domain)
    if reference is None:
        return record
    source = runs.get(reference.run_id)
    if source is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "referenced_run_registration_missing"},
        )
    return replace(record, data=_encode_step_envelope(reference.project(source)))


def _encode_checkpoint_registration_refs(backup: NativeStepBackup, runs: Mapping[str, RunRecord]) -> dict[str, object]:
    result = backup.to_json()
    for row in backup.runs:
        if runs.get(row["run_id"]) != _run_from_native_row(row):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "checkpoint_run_differs_from_canonical_registration",
                },
            )
    result["run_refs"] = [{"run_id": row["run_id"], "managed_start_key": row["managed_start_key"]}
                          for row in result["runs"]]
    del result["runs"]
    return result


def _decode_checkpoint_registration_refs(entry: Mapping[str, object], runs: Mapping[str, RunRecord]) -> NativeStepBackup:
    from ..steps import decode_native_store_key
    value = {key: item for key, item in entry.items() if key != "group_id"}
    identifiers = value.pop("run_refs", None)
    if ("runs" in value or not isinstance(identifiers, list)
            or any(not isinstance(item, Mapping) or set(item) != {"run_id", "managed_start_key"}
                   or not isinstance(item["run_id"], str) for item in identifiers)
            or len({item["run_id"] for item in identifiers}) != len(identifiers)):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "checkpoint_run_registration_refs_invalid"},
        )
    try:
        store_key = decode_native_store_key(value["store_key"])
        rows = []
        for reference in identifiers:
            identity = reference["run_id"]
            row = _run_json(runs[identity])
            row["managed_start_key"] = reference["managed_start_key"]
            row.update(store_key=value["store_key"], store_locator=native_store_locator(store_key),
                       started_at=runs[identity].started_at.isoformat(), metadata=json.dumps(row["metadata"]))
            rows.append(row)
        value["runs"] = rows
        return NativeStepBackup.from_json(value)
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "storage_snapshot",
                "reason": "checkpoint_run_registration_reference_restore_failed",
            },
        ) from error


def _validate_native_partition(store_key: bytes, namespace: str, tenant_id: str) -> None:
    from ._step_store import SqlStepStore

    if store_key != SqlStepStore.scope_key(namespace=namespace, tenant_id=tenant_id):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_store_key_does_not_match_scope"},
        )


def _validate_native_checkpoint_payloads(
    backup: NativeStepBackup, closure: NativeMessageClosure,
    payloads: Mapping[tuple[bytes, str], bytes],
) -> None:
    from ._step_store import SqlStepStore

    try:
        SqlStepStore.validate_backup_payloads(backup, closure, payloads)
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_payload_decode_failed"},
        ) from error


def _expand_snapshot_native_content(
    record: StoredRecord,
    rows: Mapping[str, tuple[Sequence[Mapping[str, object]], Sequence[Mapping[str, object]]]],
    payloads: Mapping[str, Mapping[tuple[bytes, str], bytes]], *, namespace: str, tenant_id: str,
    event_backups: Mapping[str, NativeStepBackup] | None = None,
) -> StoredRecord:
    if record.kind not in {"execution", "tool_operation"}:
        return record
    value = decode_envelope(record.data).value["payload"]
    is_execution = record.kind == "execution"
    slots = execution_payload_slots(value) if is_execution else tool_payload_slots(value)
    restored = {}
    for _path, payload in slots:
        event_reference = None if is_execution else native_tool_error_reference(payload)
        if event_reference is not None:
            from ._step_store import SqlStepStore
            from ..steps import decode_native_replay_key
            _validate_native_partition(event_reference.store_key, namespace, tenant_id)
            backup = (event_backups or {}).get(event_reference.group_id)
            if backup is None or backup.store_key != event_reference.store_key:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "native_event_checkpoint_missing_or_wrong_store",
                    },
                )
            try:
                matching = [row for row in backup.events if row["run_id"] == event_reference.run_id
                            and decode_native_replay_key(row["idempotency_key"]) == event_reference.replay_key]
                if len(matching) != 1:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "storage_snapshot",
                            "reason": "native_event_reference_does_not_resolve_uniquely",
                        },
                    )
                run = next((row for row in backup.runs if row["run_id"] == event_reference.run_id), None)
                event = SqlStepStore.decode_started_row(matching[0], expected_store_key=backup.store_key, run=run)
                fields = value["fields"]
                restored[event_reference] = restore_native_tool_error_payload(event_reference, event,
                    operation_id=fields["tool_operation_id"], tool_name=fields["tool_name"],
                    tool_call_id=fields["tool_call_id"], fence=record.lease_fence, error_code=fields["error_code"])
            except (ValueError, TypeError, KeyError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "storage_snapshot",
                        "reason": "native_event_reference_projection_decode_failed",
                    },
                ) from error
            continue
        reference = ((native_user_input_reference(payload) or native_text_reference(payload)) if is_execution
                     else (native_tool_arguments_reference(payload) or native_tool_result_reference(payload)))
        if reference is None or reference in restored:
            continue
        root = reference.root
        if is_execution:
            binding = binding_reference(value["fields"].get("binding"))
            if binding is None or binding[0] != root.group_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        _validate_native_partition(root.store_key, namespace, tenant_id)
        owner = rows.get(root.group_id)
        if owner is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_content_owner_missing"},
            )
        identities = NativeMessageClosure(owner[0]).message_identities(root.store_key, root.slices)
        if len(identities) != 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_owner_is_not_unique"},
            )
        key = root.store_key, identities[0]
        bodies = {(row["store_key"], row["sha256"]): row for row in owner[1]}
        row = bodies.get(key)
        encoded = payloads.get(root.group_id, {}).get(key)
        if row is None or encoded is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "native_message_content_row_or_encoded_payload_missing",
                },
            )
        content = validate_native_message_content(row, group_id=root.group_id,
            content_scope=archive_content_scope(namespace, tenant_id))
        _validate_archive_content(content, encoded)
        raw = decode_payload_bytes(encoded, codec=content.compression,
            raw_digest=content.raw_digest, raw_size=content.raw_size)
        if is_execution and _path == ("stored_user_input",):
            restored[reference] = restore_native_user_input(reference, raw)
        elif not is_execution and _path == "arguments_payload":
            restored[reference] = restore_native_tool_arguments_payload(reference, raw)
        else:
            restored[reference] = (restore_native_text_payload(reference, raw) if is_execution
                                   else restore_native_tool_result_payload(reference, raw))
    return (expand_native_execution_content(record, restored) if is_execution
            else expand_native_tool_content(record, restored))


async def _capture_native_payloads(
    group_id: str, sequences: list[dict[str, object]], messages: list[dict[str, object]],
    *, budget: _SnapshotCaptureBudget, objects: ObjectStore, backup: NativeStepBackup | None,
) -> dict[tuple[bytes, str], bytes]:
    # Reserve the entire reachable encoded and decoded inventory before opening
    # an object or decompressing an inline body. Row metadata was already charged.
    contents = []
    required_bytes = required_entries = 0
    for row in messages:
        content = ContentRecord.from_native_row(row)
        required_bytes += content.raw_size
        for ref in content.object_refs():
            required_bytes += ref.size
            required_entries += 1
        contents.append(content)
    if (budget.entries + required_entries > budget.limits.max_entries
            or budget.byte_size + required_bytes > budget.limits.max_bytes):
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    budget.entries += required_entries
    budget.byte_size += required_bytes
    encoded_payloads, raw_payloads = {}, {}
    for row, content in zip(messages, contents, strict=True):
        validate_native_message_content(row, group_id=group_id, verify_inline=False)
        encoded = await _read_content_payload(content, lambda ref: read_object(
            objects, ref.key, expected_digest=ref.digest, expected_size=ref.size))
        raw = decode_payload_bytes(encoded, codec=content.compression,
                                   raw_digest=content.raw_digest, raw_size=content.raw_size)
        decode_model_message_payloads((raw,))
        identity = row["store_key"], row["sha256"]
        encoded_payloads[identity] = encoded
        raw_payloads[identity] = raw
    if backup is not None:
        _validate_native_checkpoint_payloads(backup, NativeMessageClosure(sequences), raw_payloads)
    return encoded_payloads


async def _read_native_messages(
    store: SqlStateStore, roots: list[NativeMessageRoot], *, budget: _SnapshotCaptureBudget,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    from sqlalchemy import and_, or_, select
    from ._step_schema import native_message_sql_tables

    tables = native_message_sql_tables()

    async def read(transaction: StateTransaction) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        if not isinstance(transaction, SqlStateRowReader):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        nodes = tables["ai_message_sequences"]
        columns = ("store_key", "sha256", "message_sha256", "tree_count",
                   "left_sha256", "right_sha256", "next_sha256")
        sequences = []
        after = None
        partitions = sorted({root.store_key for root in roots})
        while True:
            limit = budget.page_size(128)
            statement = select(*(nodes.c[name] for name in columns)).where(
                nodes.c.store_locator.in_(tuple(native_store_locator(partition) for partition in partitions)),
                nodes.c.store_key.in_(partitions))
            if after is not None:
                statement = statement.where(or_(nodes.c.store_key > after[0],
                    and_(nodes.c.store_key == after[0], nodes.c.sha256 > after[1])))
            rows = await transaction.read_sql_rows(store.context,
                statement.order_by(nodes.c.store_key, nodes.c.sha256).limit(limit))
            for row in rows:
                budget.accept(encode_native_sequence_row(row))
                sequences.append(dict(row))
            if len(rows) < limit:
                break
            after = rows[-1]["store_key"], rows[-1]["sha256"]
        closure = NativeMessageClosure(sequences)
        for root in roots:
            closure.mark(root.store_key, root.slices)
        sequences = [row for row in sequences if (row["store_key"], row["sha256"]) in closure.retained_sequences]
        messages = []
        table = tables["ai_messages"]
        for partition in partitions:
            identities = sorted(identity for scope, identity in closure.retained_messages if scope == partition)
            offset = 0
            while offset < len(identities):
                batch = identities[offset:offset + budget.page_size(128)]
                rows = await transaction.read_sql_rows(store.context, select(
                    table.c.store_key, table.c.sha256, table.c.message,
                    table.c.compression, table.c.raw_size, table.c.payload_json).where(
                    table.c.store_locator == native_store_locator(partition),
                    table.c.store_key == partition, table.c.sha256.in_(batch)).order_by(table.c.sha256))
                if len(rows) != len(batch):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "storage_snapshot", "reason": "ordinary_turn_binding_rows_incomplete"},
                    )
                for row in rows:
                    budget.accept(encode_native_message_row(row))
                    messages.append(dict(row))
                offset += len(batch)
        return sequences, messages
    return await store.read(read)


async def _insert_native_messages(
    transaction: SqlStateTransaction, store: SqlStateStore,
    entries: list[tuple[list[dict[str, object]], list[dict[str, object]]]],
) -> None:
    from ._step_schema import native_message_sql_tables

    tables = native_message_sql_tables()

    async def insert(session: "AsyncSession") -> None:
        for sequences, messages in entries:
            for name, rows in (("ai_messages", messages), ("ai_message_sequences", sequences)):
                table = tables[name]
                if not rows:
                    continue
                # Include the derived locator in the per-row portable bind budget.
                batch_size = min(128, 999 // (len(rows[0]) + 1))
                for start in range(0, len(rows), batch_size):
                    await store.context.run_statement(store.context.dialect.insert_immutable_many(
                        session, table=table,
                        rows=[dict(row, store_locator=native_store_locator(row["store_key"]))
                              for row in rows[start:start + batch_size]],
                        index_elements=("store_locator", "sha256"), conflict_column="id"))
            from ._native_content_index import index_nodes
            partitions = sorted({row["store_key"] for row in sequences})
            for partition in partitions:
                await index_nodes(store.context, session, partition,
                                  tuple(row for row in sequences if row["store_key"] == partition), partial_restore=True)
    await transaction.run_sql(store.context, insert)


def _mark_ordinary_bindings(
    closures: Mapping[str, ArchiveClosure], scope: object, rows: Mapping[str, list[dict[str, object]]],
    *, namespace: str, tenant_id: str,
) -> set[str]:
    from ._archive import archive_content_identity

    if not rows["turns"]:
        if scope is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "ordinary_binding_scope_present_without_turns"},
            )
        return set()
    if not isinstance(scope, str) or scope not in closures:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "ordinary_binding_scope_not_declared"},
        )
    closure = closures[scope]
    content_scope = archive_content_scope(namespace, tenant_id)
    identities = set()
    for row in rows["turns"]:
        digest = row["binding_key"]
        if isinstance(digest, bytes):
            digest = digest.hex()
        identities.add(archive_content_identity("execution-binding", digest))
    for identity in identities:
        closure.mark_content(scope, content_scope, identity)
    return identities


def _mark_archive_value(closures: Mapping[str, ArchiveClosure], value: object) -> None:
    for root in iter_archive_roots(value):
        closure = closures.get(root.scope_id)
        if closure is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "archive_chunk_scope_not_declared"},
            )
        closure.mark(root)
    for scope, content_scope, identity in iter_archive_content_refs(value):
        closure = closures.get(scope)
        if closure is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "archive_payload_scope_not_declared"},
            )
        closure.mark_content(scope, content_scope, identity)


async def _read_content_payload(
    content: ContentRecord, reader: Callable[[ObjectRef], Awaitable[bytes]],
) -> bytes:
    if content.payload is None:
        return cast(bytes, content.body)
    return await read_attachment_payload(content.payload, read_object=reader)


def _validate_archive_content(content: ContentRecord, encoded: object) -> None:
    if not isinstance(encoded, bytes):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "archive_content_is_not_bytes"},
        )
    decode_payload_bytes(encoded, codec=content.compression,
                         raw_digest=content.raw_digest, raw_size=content.raw_size)


def _decode_snapshot_stream_key(value: object) -> bytes:
    if not isinstance(value, str) or not 2 <= len(value) <= 2 * STREAM_KEY_MAX_BYTES:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_stream_key_length_or_type_invalid"},
        )
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_stream_key_not_hex"},
        ) from error
    if decoded.hex() != value:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_stream_key_not_canonical_hex"},
        )
    try:
        return validate_stream_key(decoded)
    except ValueError as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_stream_key_binary_format_invalid"},
        ) from error


def _decode_snapshot_sequences(value: object) -> Mapping[bytes, int]:
    if not isinstance(value, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "snapshot_sequence_entries_not_list"},
        )
    sequences: dict[bytes, int] = {}
    for raw in value:
        if not isinstance(raw, Mapping) or set(raw) != {"stream_key", "value"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "snapshot_sequence_entry_fields_invalid"},
            )
        key = _decode_snapshot_stream_key(raw["stream_key"])
        sequence = raw["value"]
        if (
            key in sequences
            or isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or sequence < 1
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "snapshot_sequence_key_duplicate_or_value_invalid",
                },
            )
        sequences[key] = sequence
    return sequences


async def _insert_snapshot_values(
    transaction: StateTransaction,
    records: tuple[StoredRecord, ...],
    facts: tuple[StoredFact, ...],
    operations: tuple[StoredOperation, ...],
    sequences: Mapping[bytes, int],
) -> None:
    await transaction.insert_records(records)
    await transaction.insert_facts(facts)
    for operation in operations:
        await transaction.insert_operation(operation)
    if sequences:
        restored = await transaction.reserve_sequences(sequences)
        if dict(restored) != dict(sequences):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "restored_sequence_high_water_mismatch"},
            )


async def _snapshot_chunk(value: bytes) -> AsyncIterator[bytes]:
    yield value


async def _put_snapshot_object(
    object_store: ObjectStore,
    key: str,
    value: bytes,
) -> None:
    digest = hashlib.sha256(value).hexdigest()
    current = await object_store.stat(key)
    if current is not None:
        if current.digest != digest or current.size != len(value):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        await read_object(
            object_store,
            key,
            expected_digest=digest,
            expected_size=len(value),
        )
        return
    await object_store.put(
        key,
        _snapshot_chunk(value),
        expected_size=len(value),
        expected_digest=digest,
    )


from ._capability_marker import ensure_capability_partition_marker
from ._snapshot import snapshot_object_ref_from_payload, snapshot_object_ref_payload

__all__ = ['RunRegistrationCleanupResult', 'parse_storage_snapshot_manifest', 'snapshot_manifest_usage', 'snapshot_manifest_identity', 'RuntimeSnapshotOperations', 'SnapshotExclusiveGuard', 'SnapshotLimits', 'SnapshotResources', 'ensure_capability_partition_marker', 'has_capability_partition_marker', 'restore_snapshot', 'snapshot_object_ref_from_payload', 'snapshot_object_ref_payload']
