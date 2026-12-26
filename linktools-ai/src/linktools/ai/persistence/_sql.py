#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SQL implementation of the backend-neutral Runtime StateStore."""

import asyncio
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from time import time
from typing import TYPE_CHECKING
from uuid import uuid4

from ..errors import AIError, ErrorCode, current_error_log_id
from ..storage import (
    CacheBackend,
    IntegrityViolationKind,
    MySQLDialect,
    PostgreSQLDialect,
    SQLiteDialect,
    SqlStorageContext,
    create_sql_storage_context,
)
from ._content_reference_projection import content_reference_slot
from ._plan import PersistenceDomain
from ._record_cache import StateRecordCache
from ._record_owner import RECORD_OWNER_TABLES, record_owner_columns, record_owner_rows
from ._run_counters import RUN_COUNTER_COLUMNS, run_counter_streams
from ._schema import build_runtime_sql_metadata
from ._state_row_fields import _row_nonnegative_int
from .state import (
    STATE_GROUP_ARCHIVE_KEY,
    STATE_GROUP_METADATA_KEY,
    FactScanCursor,
    GroupRecordReader,
    OperationScanCursor,
    RecordQuery,
    RecordScanCursor,
    StateCallback,
    StateGroupCallback,
    StateGroupTransaction,
    StateStorageGroup,
    StateStore,
    StateTransaction,
    StateTransactionNestingError,
    StoredRecord,
    active_state_group_transaction,
    active_state_scope,
    active_state_transaction,
    bind_state_scope,
    record_key,
    reset_state_transaction,
    standalone_store_key,
    state_content_members,
    validate_record_key,
    validate_store_key,
)

if TYPE_CHECKING:
    from sqlalchemy import MetaData
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
    from sqlalchemy.sql import Select

    from ..storage import TurnScopeIdentity
    from ._message_root import NativeMessageRoot
    from ._plan import PersistencePlan

from . import _sql_state_rows as _sql_rows
from ._sql_transaction import ValueT, _logger, _SqlTransaction, _SqlTransactionClock

_MAINTENANCE_PAGE_SIZE = 128
_ARCHIVE_SCOPE_RECORD_KEY = record_key("", "", "archive", "archive_scope", ("archive_scope_id",))


def _archive_scope_id(record: StoredRecord | None) -> str:
    scope = None if record is None else record.data.get("archive_scope_id")
    if not isinstance(scope, str) or len(scope) != 32 or any(c not in "0123456789abcdef" for c in scope):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "archive_scope_id_invalid"},
        )
    return scope


async def _configured_mysql_split_step_source(
    plan: "PersistencePlan", stores: Mapping[PersistenceDomain, StateStore],
) -> "tuple[SqlStateStore, str, SqlStateStore] | None":
    """Recognize provisioned MySQL routes without activating split execution."""
    execution, checkpoint, conversation = (
        PersistenceDomain.EXECUTION, PersistenceDomain.CHECKPOINT, PersistenceDomain.CONVERSATION,
    )
    durable_domains = plan.durable_domains
    if plan.checkpoint is None or any(
        plan.route(domain).kind != "sql" or domain not in durable_domains
        for domain in (execution, checkpoint, conversation)
    ):
        return None
    source, step, target = stores[execution], stores[checkpoint], stores[conversation]
    if (
        not isinstance(source, SqlStateStore)
        or not isinstance(step, SqlStateStore)
        or not isinstance(target, SqlStateStore)
    ):
        return None
    source_group, target_group = source.storage_group, target.storage_group
    if (
        not isinstance(source_group, SqlStateStorageGroup)
        or not isinstance(target_group, SqlStateStorageGroup)
        or step.storage_group is not source_group
        or source_group is target_group
        or type(source_group.context.dialect) is not MySQLDialect
        or type(target_group.context.dialect) is not MySQLDialect
    ):
        return None
    source_id = await source_group._existing_archive_scope_id()
    if source_id is None:
        return None
    target_id = await target_group._existing_archive_scope_id()
    # Like the SQL context itself, this proof assumes each route stays bound
    # to one logical database. Identical identities are aliases or copies,
    # neither of which is safe to use as a split pair.
    if target_id is None or target_id == source_id:
        return None
    from ._step_schema import build_step_domain_sql_metadata

    build_step_domain_sql_metadata((checkpoint,), metadata=source_group.metadata)
    group_id, archive_store = source_group.opened_archive or await source_group._bind_open_archive(source_id)
    return source, group_id, archive_store


class _SqlGroupTransaction:
    def __init__(
        self,
        group: "SqlStateStorageGroup",
        transactions: Mapping[StateStore, "_SqlTransaction"],
    ) -> None:
        self._group = group
        self._transactions = transactions
        self._native_message_rows: dict[object, tuple[Mapping[str, object], ...]] = {}

    def transaction(self, store: StateStore) -> "_SqlTransaction":
        if store.storage_group is not self._group:
            raise RuntimeError("store does not belong to this StateStorageGroup")
        try:
            return self._transactions[store]
        except KeyError as error:
            raise RuntimeError(
                "store was not enlisted in the StateStorageGroup transaction"
            ) from error

    def supports_clocked_records(self) -> bool:
        return type(self._group.context.dialect) in (SQLiteDialect, MySQLDialect, PostgreSQLDialect)

    async def observe_record(self, store: StateStore, key: bytes) -> tuple[StoredRecord, datetime] | None:
        active = active_state_scope()
        if active is None or active.writable or active.record_reader is not self:
            raise StateTransactionNestingError("record observations require an active read snapshot")
        return await self.transaction(store).observe_record(key)

    async def get_records(
        self, requests: Mapping[StateStore, Sequence[bytes]],
    ) -> Mapping[StateStore, Mapping[bytes, StoredRecord]]:
        active_state_group_transaction(self._group, tuple(requests), writable=False)
        active = active_state_scope()
        if active is None or active.record_reader is not self:
            raise StateTransactionNestingError("group record reader is outside its transaction")
        unique: dict[StateStore, tuple[bytes, ...]] = {}
        transactions: dict[StateStore, _SqlTransaction] = {}
        for store, keys in requests.items():
            for key in keys:
                validate_record_key(key)
            unique[store] = tuple(dict.fromkeys(keys))
            transactions[store] = self.transaction(store)
        missing = {
            store: tuple(key for key in keys if key not in transactions[store]._record_cache)
            for store, keys in unique.items()
        }
        for store, keys in tuple(missing.items()):
            transaction = transactions[store]
            payload_keys = tuple(key for key in keys if transaction._is_payload_key(key))
            if payload_keys:
                await transaction.get_records(payload_keys)
                missing[store] = tuple(key for key in keys if key not in payload_keys)
        for batch in self._record_read_batches(missing):
            first = transactions[next(iter(batch))]
            statement = self._record_read_statement(batch)
            rows = (await first._execute(statement)).mappings().all()
            records: dict[bytes, dict[bytes, StoredRecord]] = {}
            for row in rows:
                record = _sql_rows._record_from_row(row)
                records.setdefault(row["store_key"], {})[record.key] = record
            for store, keys in batch.items():
                transaction = transactions[store]
                found = records.get(transaction._store_key, {})
                transaction._record_cache.update((key, found.get(key)) for key in keys)
        return {
            store: {key: value for key in keys
                    if (value := transactions[store]._record_cache[key]) is not None}
            for store, keys in unique.items()
        }

    async def read_content_references(
        self, *, owner_store: StateStore, owner_keys: Sequence[bytes], content_store: StateStore,
        content_scope_key: bytes, content_paths: Sequence[tuple[str, ...]],
        additional_records: Mapping[StateStore, Sequence[bytes]] | None = None,
        owner_query: RecordQuery | None = None,
        native_root_paths: Sequence[tuple[str, ...]] = (),
        fixed_projection: bool = False,
        terminal_write_sources: bool = False,
    ) -> Mapping[StateStore, Mapping[bytes, StoredRecord]] | None:
        from ._archive import archive_scope_parts, validate_archive_content_identity
        from ._content_reference_sql import (
            content_reference_batch_size,
            content_reference_statement,
        )
        from ._step_payload_owner import payload_record_from_row

        active_state_group_transaction(self._group, (owner_store, content_store, *(additional_records or {})), writable=False)
        active = active_state_scope()
        if active is None or active.record_reader is not self:
            raise StateTransactionNestingError("content source reader is outside its transaction")
        owner, content = self.transaction(owner_store), self.transaction(content_store)
        dialect = owner._context.dialect.name
        terminal_write_sources = (terminal_write_sources and active.writable
                                  and self.supports_clocked_records())
        if dialect not in {"sqlite", "mysql", "postgresql"}:
            return None
        paths = tuple(dict.fromkeys(content_paths))
        native_paths = (() if active.writable else tuple(dict.fromkeys(native_root_paths)))
        if (len(native_paths) > 4 or any(not path or len(path) > 16
                or any(not isinstance(part, str) or not part for part in path) for path in native_paths)):
            raise ValueError("native content requires bounded declared root paths")
        if (not paths or len(paths) > 16 or any(not path or len(path) > 16
                or any(not isinstance(part, str) or not part for part in path) for path in paths)):
            raise ValueError("content references require bounded explicit JSON paths")
        content_columns = ()
        if fixed_projection:
            projected = tuple(content_reference_slot(path) for path in paths)
            native_projected = tuple(content_reference_slot(path) for path in native_paths)
            if (any(slot is None or slot.codec is None for slot in projected)
                    or any(slot is None or slot.codec is not None for slot in native_projected)):
                raise ValueError("SQL content capture requires declared lookup slots")
            content_columns = tuple(slot.column for slot in (*projected, *native_projected))
        keys = tuple(dict.fromkeys(validate_record_key(key) for key in owner_keys))
        if owner_query is not None and (keys or additional_records or owner_query.kind != "tool_operation"
                or owner_query.scope_key is None and owner_query.parent_key is None):
            raise ValueError("content owner queries require one scoped tool selection")
        namespace, tenant = archive_scope_parts(content_scope_key)
        typed_payloads = (content._store_key == STATE_GROUP_ARCHIVE_KEY
                          and any(path[-1] == "$execution_payload" for path in paths))

        def reference_keys(record: StoredRecord) -> tuple[bytes, ...]:
            references = []
            for path in paths:
                value = record.data
                for part in path:
                    value = value.get(part) if isinstance(value, Mapping) else None
                if not isinstance(value, str):
                    continue
                try:
                    identity = validate_archive_content_identity(value)
                except AIError:
                    continue  # Typed decoding rejects malformed references.
                references.append(record_key(namespace, tenant, "archive", "archive_content", (identity,)))
            return tuple(references)

        required = []
        warm_references: dict[bytes, tuple[bytes, ...]] = {}
        for key in keys:
            if key not in owner._record_cache:
                required.append(key)
                continue
            record = owner._record_cache[key]
            if record is None:
                continue
            native_missing = False
            for path in native_paths:
                from ._message_root import NativeMessageRoot

                value = record.data
                for part in path:
                    value = value.get(part) if isinstance(value, Mapping) else None
                if value is None:
                    continue
                try:
                    root = NativeMessageRoot.from_json(value)
                except (TypeError, ValueError):
                    continue  # Typed decoding rejects malformed references.
                if (len(root.slices) == 1 and root.slices[0].start == root.slices[0].count - 1
                        and root.slices[0].end == root.slices[0].count
                        and root not in self._native_message_rows):
                    native_missing = True
                    break
            if native_missing:
                required.append(key)
                continue
            warm_references[key] = reference_keys(record)
        extras = {store: tuple(dict.fromkeys(validate_record_key(key) for key in requested
                    if key not in self.transaction(store)._record_cache))
                  for store, requested in (additional_records or {}).items()}
        extras = {store: requested for store, requested in extras.items() if requested}
        if sum(map(len, extras.values())) > 32:
            await self.get_records(extras)
            extras = {}
        else:
            # Owner rows already use the same transaction's canonical read.
            # Preserve the large-batch and typed-payload fallback routes.
            extras = {store: tuple(key for key in requested
                        if store is not owner_store or key not in keys or owner._is_payload_key(key))
                      for store, requested in extras.items()}
            extras = {store: requested for store, requested in extras.items() if requested}
        extra_stores = {self.transaction(store)._store_key: store for store in extras}
        found: dict[StateStore, dict[bytes, StoredRecord]] = {owner_store: {}, content_store: {}}
        found.update({store: {} for store in extras if store not in found})
        size = max(1, content_reference_batch_size(len(paths), native_path_count=len(native_paths))
                   - (sum(map(len, extras.values())) * 3 + 5) // 6)
        offsets = (0,) if owner_query is not None else range(0, len(required), size)
        for offset in offsets:
            batch = tuple(required[offset:offset + size])
            statement = content_reference_statement(
                self._group.metadata, dialect=dialect, owner_store_key=owner._store_key, owner_keys=batch,
                content_store_key=content._store_key, content_scope_key=content_scope_key, content_paths=paths,
                typed_payloads=typed_payloads,
                additional_records={self.transaction(store)._store_key: requested for store, requested in extras.items()} if offset == 0 else None,
                owner_statement=(_sql_rows._record_query_statement(self._group.metadata, owner._store_key, owner_query,
                                     content_columns=content_columns)
                                 if owner_query is not None else None),
                native_root_paths=native_paths, fixed_projection=fixed_projection,
                terminal_write_sources=terminal_write_sources,
            )
            capture_time = terminal_write_sources and owner._clock._now is None
            if capture_time:
                from sqlalchemy import func

                # PostgreSQL audit time is transaction-start NOW, not the
                # independently fresh statement clock used by lease guards.
                clock = (func.now() if type(owner._context.dialect) is PostgreSQLDialect
                         else owner._context.dialect.read_snapshot_time_expression())
                statement = statement.add_columns(clock.label("terminal_source_time"))
            captured_rows = tuple((await owner._execute(statement)).mappings())
            if capture_time and captured_rows:
                owner._clock._now = owner._context.dialect.decode_database_time(captured_rows[0]["terminal_source_time"])
            # UNION order is unspecified; seed owner rows before decoding source locators.
            for row in captured_rows:
                if row["source_kind"] == 0:
                    if row["store_key"] != owner._store_key or owner_query is None and row["key"] not in batch:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "content_owner_record_lookup_mismatch"},
                        )
                    record = _sql_rows._record_from_row(row)
                    owner._record_cache[record.key] = record
                    found[owner_store][record.key] = record
            for row in captured_rows:
                kind = row["source_kind"]
                if kind == 0:
                    continue
                if kind == 4:
                    from ..steps import native_store_key
                    from ._message_root import NativeMessageRoot

                    if row["store_key"] != owner._store_key or owner_query is None and row["key"] not in batch:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "native_content_owner_lookup_mismatch"},
                        )
                    slot = row["native_slot"]
                    if type(slot) is not int or not 0 <= slot < len(native_paths):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "native_content_source_slot_invalid"},
                        )
                    record = found[owner_store].get(row["key"])
                    if record is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "native_content_target_record_missing"},
                        )
                    value = record.data
                    for part in native_paths[slot]:
                        value = value.get(part) if isinstance(value, Mapping) else None
                    try:
                        root = NativeMessageRoot.from_json(value)
                    except (TypeError, ValueError):
                        # Ordinary typed decoding still rejects malformed references.
                        continue
                    opened = self._group.opened_archive
                    if (opened is None or root.group_id != opened[0]
                            or root.store_key != native_store_key(namespace, tenant)):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "native_content_root_route_mismatch"},
                        )
                    if len(root.slices) != 1:
                        continue
                    item = root.slices[0]
                    if item.start != item.count - 1 or item.end != item.count:
                        continue
                    if row["native_sha256"] is not None and row["native_sha256"] != item.first:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "native_content_body_hash_mismatch"},
                        )
                    self._native_message_rows[root] = (() if row["native_sha256"] is None else ({
                        name.removeprefix("native_"): value for name, value in row.items()
                        if name.startswith("native_") and name != "native_slot"},))
                    continue
                if kind == 3:
                    target_store = extra_stores.get(row["store_key"])
                    if target_store is None or row["key"] not in extras[target_store]:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "auxiliary_record_lookup_mismatch"},
                        )
                    transaction = self.transaction(target_store)
                    record = _sql_rows._record_from_row(row)
                    if terminal_write_sources:
                        for stream, column in zip(run_counter_streams(record.key, store_key=transaction._store_key), RUN_COUNTER_COLUMNS):
                            transaction._sequence_cache.setdefault(stream, 0 if row[column] is None else _row_nonnegative_int(row[column]))
                elif kind == 2:
                    record = payload_record_from_row({key.removeprefix("typed_"): value
                        for key, value in row.items() if key.startswith("typed_")})
                    target_store, transaction = content_store, content
                else:
                    target_store, transaction = (owner_store, owner) if kind == 0 else (content_store, content)
                    if kind not in {0, 1} or row["store_key"] != transaction._store_key:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "joined_record_kind_or_store_mismatch"},
                        )
                    record = _sql_rows._record_from_row(row)
                    if kind == 0 and owner_query is None and record.key not in batch:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "joined_record_outside_batch"},
                        )
                transaction._record_cache[record.key] = record
                found[target_store][record.key] = record
            for key in batch:
                owner._record_cache.setdefault(key, None)
        if required:
            for store, requested in extras.items():
                for key in requested:
                    transaction = self.transaction(store)
                    transaction._record_cache.setdefault(key, None)
                    if terminal_write_sources:
                        for stream in run_counter_streams(key, store_key=transaction._store_key):
                            transaction._sequence_cache.setdefault(stream, 0)
        # Warm owners already belong to this snapshot. Route their unresolved
        # bodies through the canonical keyed reader, after the cold join has
        # seeded any shared content and without reloading the owner rows.
        body_keys = tuple(dict.fromkeys(
            key for addresses in warm_references.values() for key in addresses
            if key not in content._record_cache and (typed_payloads or not content._is_payload_key(key))
        ))
        reads = dict(extras) if not required else {}
        if body_keys:
            reads[content_store] = (*reads.get(content_store, ()), *body_keys)
        if reads:
            await self.get_records(reads)
        found[owner_store].update((key, record) for key in keys if (record := owner._record_cache.get(key)) is not None)
        for record in tuple(found[owner_store].values()):
            addresses = warm_references.get(record.key)
            for target in reference_keys(record) if addresses is None else addresses:
                if (source := content._record_cache.get(target)) is not None:
                    found[content_store][target] = source
        return found

    def captured_native_message_rows(
        self, context: "SqlStorageContext", roots: Sequence["NativeMessageRoot"],
    ) -> tuple[Mapping[str, object], ...] | None:
        active = active_state_scope()
        if (active is None or active.writable or active.record_reader is not self
                or context is not self._group._context):
            return None
        if any(root not in self._native_message_rows for root in roots):
            return None
        rows = []
        seen = set()
        for request, root in enumerate(roots):
            # The existing range decoder aliases repeated identical slices.
            if root.slices[0] in seen:
                continue
            seen.add(root.slices[0])
            rows.extend(dict(row, request=request, span=0, position=0)
                        for row in self._native_message_rows[root])
        return tuple(rows)

    @classmethod
    def _record_read_batches(
        cls, requests: Mapping[StateStore, Sequence[bytes]],
    ) -> Iterator[Mapping[StateStore, tuple[bytes, ...]]]:
        # One partition bind and two per key (raw identity and locator).
        # Owner projection constants are inlined and do not consume binds.
        batch: dict[StateStore, tuple[bytes, ...]] = {}
        used = 0
        for store, keys in requests.items():
            offset = 0
            while offset < len(keys):
                if _sql_rows._GROUP_RECORD_BIND_BUDGET - used < 3:
                    yield batch
                    batch, used = {}, 0
                count = min(len(keys) - offset, (_sql_rows._GROUP_RECORD_BIND_BUDGET - used - 1) // 2)
                batch[store] = tuple(keys[offset:offset + count])
                offset += count
                used += 2 * count + 1
                if offset < len(keys):
                    yield batch
                    batch, used = {}, 0
        if batch:
            yield batch

    def _record_read_statement(
        self, requests: Mapping[StateStore, Sequence[bytes]],
    ) -> "Select":
        from sqlalchemy import and_, or_, select

        table = record_owner_rows(self._group.metadata, keys=tuple(key for keys in requests.values() for key in keys))
        return select(*record_owner_columns(table)).where(or_(*(and_(
            table.c.store_key == self.transaction(store)._store_key,
            _sql_rows._keys_match(table.c.key, tuple(validate_record_key(key) for key in keys)),
        ) for store, keys in requests.items())))


class SqlStateStorageGroup:
    """Own one SQL context and one physical transaction for its logical stores.

    ``native_content_index`` declares provisioned native owner tables; it never
    probes or creates them. Binding a native partition makes the same promise.
    """

    def __init__(
        self,
        context: SqlStorageContext,
        metadata: "MetaData",
        *,
        owns_context: bool = False,
        read_only: bool = False,
        uses_archive: bool = False,
        native_content_index: bool = False,
        archive_cache: CacheBackend | None = None,
        defer_write_access_probe: bool = False,
    ) -> None:
        self._context = context
        self._metadata = metadata
        self._owns_context = owns_context
        self._read_only = read_only
        self._defer_write_access_probe = defer_write_access_probe
        self._mutation_lock = (
            asyncio.Lock() if context.dialect.single_writer else None
        )
        self._close_lock = asyncio.Lock()
        self._closed = False
        self._initialized = False
        self._members: dict[bytes, SqlStateStore] = {}
        self._archive_cache = archive_cache
        self._archive_member: SqlStateStore | None = None
        self._opened_archive: tuple[str, SqlStateStore] | None = None
        self._archive_scope_initialized = False
        self._archive_on_mutation = uses_archive
        self._owned_members: set[SqlStateStore] = set()
        self._native_content_index = native_content_index

    def bind_native_partition(self, store_key: bytes) -> None:
        """Enable publication validation for explicitly provisioned Native tables."""
        from ..steps import native_store_locator
        native_store_locator(store_key)
        self._native_content_index = True

    def add_member(self, store: "SqlStateStore") -> None:
        self._members.setdefault(store.store_key, store)

    async def open_partition(
        self, key: bytes, *, create: bool = False,
    ) -> "SqlStateStore | None":
        validate_store_key(key)
        if active_state_scope() is not None:
            raise StateTransactionNestingError("open_partition must run outside a state callback")
        await self.initialize()
        if create and self._read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY)
        existing = self._members.get(key)
        if existing is not None:
            return existing
        if not create:
            from sqlalchemy import func, literal, select, union

            statements = [
                select(self._metadata.tables[name].c.store_key).where(
                    self._metadata.tables[name].c.store_key == key,
                )
                for name in (*RECORD_OWNER_TABLES, "ai_state_facts",
                             "ai_state_counters", "ai_state_operations")
            ]
            if key == STATE_GROUP_ARCHIVE_KEY:
                messages = _sql_rows._payload_table(self._metadata)
                statements.append(select(literal(key)).where(func.substr(messages.c.store_key, 1, 14) == b"\x00\x0cstep_payload"))
            async with self._session() as session:
                result = await self._context.run_statement(session.execute(union(*statements).limit(1)))
                if result.first() is None:
                    return None
        return await self._open_partition(key)

    @property
    def opened_archive(self) -> tuple[str, "SqlStateStore"] | None:
        return self._opened_archive

    async def _existing_archive_scope_id(self) -> str | None:
        """Read an initialized resource identity without provisioning or scanning content."""
        if active_state_scope() is not None:
            raise StateTransactionNestingError("archive identity lookup must run outside a state callback")
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if not self._initialized:
            return None
        if self._opened_archive is not None:
            return self._opened_archive[0]
        async with self._session() as session:
            metadata = _SqlTransaction(session, self._metadata, self._context, STATE_GROUP_METADATA_KEY)
            record = await metadata.get_record(_ARCHIVE_SCOPE_RECORD_KEY)
        return None if record is None else _archive_scope_id(record)

    async def open_archive(
        self, *, create: bool = False, sqlite_nowait: bool = False,
    ) -> tuple[str, "SqlStateStore"] | None:
        if active_state_scope() is not None:
            raise StateTransactionNestingError("open_archive must run outside a state callback")
        await self.initialize()
        if create and self._read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY)
        metadata_key = STATE_GROUP_METADATA_KEY
        metadata_store = await self._open_partition(metadata_key)
        if create and self._archive_on_mutation and not self._archive_scope_initialized:
            # The mutation already establishes and confirms the archive identity.
            # Do not repeat its absence/content checks in separate read snapshots.
            async def prepare(_group: StateGroupTransaction) -> None:
                pass
            if sqlite_nowait:
                await self.mutate((metadata_store,), prepare, sqlite_nowait=True)
            else:
                await self.mutate((metadata_store,), prepare)
            if self._opened_archive is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "archive_reference_missing"},
                )
            return self._opened_archive
        key = _ARCHIVE_SCOPE_RECORD_KEY
        record = await metadata_store.read(lambda tx: tx.get_record(key))
        archive_key = STATE_GROUP_ARCHIVE_KEY
        if record is None:
            archive = await self._open_partition(archive_key)
            if await archive.read(lambda tx: tx.scan_records_page(after=None, limit=1)):
                record = await metadata_store.read(lambda tx: tx.get_record(key))
                if record is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "archive_record_missing"},
                    )
        if record is None and create:
            async def initialize_scope(tx: StateTransaction) -> StoredRecord:
                existing = await tx.get_record(key)
                if existing is not None:
                    return existing
                value = StoredRecord(
                    key=key, scope_key=None, parent_key=None,
                    kind="archive_scope", sort_key=b"archive_scope", state=None,
                    storage_revision=0, lease_owner=None, lease_fence=0,
                    lease_expires_at=None, data={"archive_scope_id": uuid4().hex},
                )
                await tx.insert_record(value)
                return value
            try:
                if sqlite_nowait:
                    record = await self.mutate(
                        (metadata_store,),
                        lambda group: initialize_scope(group.transaction(metadata_store)),
                        sqlite_nowait=True,
                    )
                else:
                    record = await metadata_store.mutate(initialize_scope)
            except AIError as error:
                if error.code is not ErrorCode.STORAGE_CONFLICT:
                    raise
                record = await metadata_store.read(lambda tx: tx.get_record(key))
                if record is None:
                    raise
        if record is None:
            return None
        return await self._bind_open_archive(_archive_scope_id(record))

    async def _bind_open_archive(self, scope: str) -> tuple[str, "SqlStateStore"]:
        self._archive_member = await self._open_partition(STATE_GROUP_ARCHIVE_KEY)
        self._archive_scope_initialized = True
        self._opened_archive = scope, self._archive_member
        return self._opened_archive

    async def _initialize_archive_scope(
        self, session: "AsyncSession", clock: "_SqlTransactionClock",
    ) -> tuple[str, bool]:
        """Establish resource identity in the first owner mutation's commit."""
        metadata_key = STATE_GROUP_METADATA_KEY
        key = _ARCHIVE_SCOPE_RECORD_KEY
        metadata = _SqlTransaction(
            session, self._metadata, self._context, metadata_key, clock=clock,
        )
        record = await metadata.get_record(key)
        if record is not None:
            return _archive_scope_id(record), True
        from sqlalchemy import func, literal, select, union_all

        # Only existence matters here; never hydrate an orphan's stored body.
        statements = [select(literal(1)).select_from(self._metadata.tables[name]).where(
            self._metadata.tables[name].c.store_key == STATE_GROUP_ARCHIVE_KEY)
            for name in RECORD_OWNER_TABLES]
        messages = _sql_rows._payload_table(self._metadata)
        statements.append(select(literal(1)).select_from(messages).where(
            func.substr(messages.c.store_key, 1, 14) == b"\x00\x0cstep_payload"))
        occupied = await self._context.run_statement(session.execute(union_all(*statements).limit(1)))
        if occupied.first() is not None:
            # Under READ COMMITTED another writer can publish between the two
            # reads. Recheck identity before treating visible content as orphaned.
            metadata = _SqlTransaction(
                session, self._metadata, self._context, metadata_key, clock=clock,
            )
            record = await metadata.get_record(key)
            return _archive_scope_id(record), True
        record = StoredRecord(
            key=key, scope_key=None, parent_key=None,
            kind="archive_scope", sort_key=b"archive_scope", state=None,
            storage_revision=0, lease_owner=None, lease_fence=0,
            lease_expires_at=None, data={"archive_scope_id": uuid4().hex},
        )
        # Another first writer may already have established this resource's
        # immutable identity. Its winning value must never be overwritten.
        await self._context.run_statement(self._context.dialect.insert_ignore_conflict(
            session, table=self._metadata.tables["ai_state_records"],
            values={**_sql_rows._record_values(record), "store_key": metadata_key},
            index_elements=("store_key", "key_locator"),
        ))

        # A competing first writer can win after our initial absence read.
        # Expose only its committed identity, never our rollback-prone candidate.
        metadata = _SqlTransaction(session, self._metadata, self._context, metadata_key, clock=clock)
        winner = await metadata.get_record(key)
        scope = _archive_scope_id(winner)
        return scope, scope != record.data["archive_scope_id"]

    async def _open_partition(self, key: bytes) -> "SqlStateStore":
        store = self._members.get(key)
        if store is None or store._closed:
            store = SqlStateStore(
                self._context.engine, metadata=self._metadata,
                context=self._context, group=self, store_key=key,
                runtime_domain="group_internal",
                cache=self._archive_cache if key == STATE_GROUP_ARCHIVE_KEY else None,
            )
            self._members[key] = store
            self._owned_members.add(store)
        await store.initialize()
        return store

    async def scan_stores(self) -> tuple["SqlStateStore", ...]:
        from sqlalchemy import func, literal, select, union

        await self.initialize()
        statements = [
            select(self._metadata.tables[name].c.store_key)
            for name in (*RECORD_OWNER_TABLES, "ai_state_facts",
                         "ai_state_counters", "ai_state_operations")
        ]
        messages = _sql_rows._payload_table(self._metadata)
        statements.append(select(literal(STATE_GROUP_ARCHIVE_KEY)).where(
            func.substr(messages.c.store_key, 1, 14) == b"\x00\x0cstep_payload"))
        async with self._session() as session:
            result = await self._context.run_statement(session.execute(union(*statements)))
            keys = tuple(_sql_rows._row_store_key(value) for value in result.scalars())
        return tuple([await self._open_partition(key) for key in keys])

    @property
    def context(self) -> SqlStorageContext:
        return self._context

    @property
    def metadata(self) -> "MetaData":
        return self._metadata

    async def initialize(self) -> None:
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if self._initialized:
            return
        await self._context.initialize()
        # Detached observation still validates writer access in its actual mutation.
        if not self._read_only and not self._defer_write_access_probe:
            await self._context.require_write_access()
        self._initialized = True
        _logger.info(
            "SQL StateStorageGroup initialized: dialect=%s tables=%s",
            self._context.dialect.name,
            len(self._metadata.tables),
        )

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                for store in self._owned_members:
                    await store.close()
                if self._owns_context:
                    await self._context.close()
            except BaseException:
                self._closed = False
                raise
            self._initialized = False
        _logger.debug("SQL StateStorageGroup closed")

    async def read(self, store: "SqlStateStore", fn: StateCallback[ValueT]) -> ValueT:
        return await self.read_many(
            (store,), lambda group: fn(group.transaction(store))
        )

    async def get_records(
        self, requests: Mapping[StateStore, Sequence[bytes]],
    ) -> Mapping[StateStore, Mapping[bytes, StoredRecord]]:
        """Read only within an existing group callback, without opening a scope."""
        transaction = active_state_group_transaction(self, tuple(requests), writable=False)
        if not isinstance(transaction, GroupRecordReader):
            raise StateTransactionNestingError("no active group record reader")
        return await transaction.get_records(requests)

    async def read_many(
        self,
        stores: Sequence["SqlStateStore"],
        fn: StateGroupCallback[ValueT],
    ) -> ValueT:
        members = state_content_members((*stores, *((self._archive_member,) if self._archive_member else ())))
        if not stores:
            raise ValueError("StateStorageGroup read requires a store")
        for store in members:
            self._ensure_member(store)
        active = active_state_transaction(members[0])
        if active is not None:
            return await fn(active_state_group_transaction(self, members, writable=False))
        domain = "runtime.state.group.read"
        async with self._session(domain=domain) as session:
            async with self._context.read_resource(session.begin(), domain, enter="begin", exit="settle"):
                await self._context.dialect.begin_consistent_read(session)
                clock = _SqlTransactionClock(session, self._context)
                transactions = self._create_transactions(members, session, clock)
                group_transaction = _SqlGroupTransaction(self, transactions)
                token = bind_state_scope(self, transactions, writable=False, record_reader=group_transaction)
                try:
                    return await fn(active_state_group_transaction(self, members, writable=False))
                finally:
                    reset_state_transaction(token)

    def _create_transactions(
        self, stores: Sequence["SqlStateStore"], session: "AsyncSession",
        clock: "_SqlTransactionClock",
        observers: list[Callable[[bool], None]] | None = None,
    ) -> dict["SqlStateStore", "_SqlTransaction"]:
        partitions: dict[bytes, _SqlTransaction] = {}
        transactions: dict[SqlStateStore, _SqlTransaction] = {}
        for store in stores:
            key = store.store_key
            if key not in partitions:
                partitions[key] = _SqlTransaction(
                    session, self._metadata, self._context, key, clock=clock, observers=observers,
                    native_content_index=self._native_content_index,
                )
            transactions[store] = partitions[key]
        return transactions

    async def mutate(
        self,
        stores: Sequence["SqlStateStore"],
        fn: StateGroupCallback[ValueT],
        *,
        sqlite_nowait: bool = False,
    ) -> ValueT:
        if self._read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY)
        if not stores:
            raise ValueError("StateStorageGroup mutation requires a store")
        for store in stores:
            self._ensure_member(store)
        # Enlist the logical archive before the callback. Its existing identity
        # is discovered inside the mutation snapshot, including a competing
        # writer's first publication; mutation callbacks are never replayed.
        if active_state_scope() is None and self._archive_on_mutation and self._archive_member is None:
            self._archive_member = await self._open_partition(STATE_GROUP_ARCHIVE_KEY)
        members = state_content_members((*stores, *((self._archive_member,) if self._archive_member else ())))
        active = active_state_transaction(members[0], writable=True)
        if active is not None:
            return await fn(active_state_group_transaction(self, members))

        captured_at = 0.0
        captures: dict[SqlStateStore, tuple[StoredRecord, ...]] = {}
        capture_tokens: dict[SqlStateStore, object] = {}
        changed: set[SqlStateStore] = set()
        confirmed = False
        pending_archive_scope: str | None = None
        observers: list[Callable[[bool], None]] = []
        aborted_observers: list[Callable[[bool], None]] = []

        async def execute(session: "AsyncSession") -> ValueT:
            nonlocal captured_at, captures, capture_tokens, changed, pending_archive_scope
            aborted_observers.extend(observers)
            observers.clear()
            captured_at = time()
            capture_tokens = {store: store._reads.capture_token for store in members}
            clock = _SqlTransactionClock(session, self._context)
            if self._archive_on_mutation and not self._archive_scope_initialized:
                pending_archive_scope, already_committed = await self._initialize_archive_scope(session, clock)
                if already_committed:
                    self._opened_archive = pending_archive_scope, self._archive_member
            transactions = self._create_transactions(members, session, clock, observers)
            group_transaction = _SqlGroupTransaction(self, transactions)
            token = bind_state_scope(self, transactions, record_reader=group_transaction)
            try:
                result = await fn(group_transaction)
                for transaction in transactions.values():
                    if transaction._mutation_error is not None:
                        raise transaction._mutation_error
                if self._native_content_index:
                    from ._native_content_index import flush_owners
                    await flush_owners(self._context, session,
                                       group_id=None if self._opened_archive is None else self._opened_archive[0])
                captures = {
                    store: tuple(record for key, record in transaction._record_cache.items()
                                 if key in transaction._guarded_record_revisions
                                 and record is not None and record.kind in {"session", "execution"})
                    for store, transaction in transactions.items()
                }
                changed_partitions = {
                    transaction._store_key for transaction in transactions.values()
                    if transaction._guarded_record_revisions or transaction._deleted_records or transaction._payloads_published
                }
                changed = {store for store in members if store.store_key in changed_partitions}
                return result
            finally:
                reset_state_transaction(token)

        lock = self._mutation_lock
        if lock is not None:
            if sqlite_nowait:
                async with asyncio.timeout(0):
                    await lock.acquire()
            else:
                await lock.acquire()
        try:
            from ._native_content_index import run_native_mutation
            result = await run_native_mutation(self._context, execute, domain="runtime.state.group",
                                               sqlite_nowait=sqlite_nowait and lock is not None)
            confirmed = True
            if pending_archive_scope is not None:
                self._opened_archive = pending_archive_scope, self._archive_member
            if self._archive_on_mutation:
                self._archive_scope_initialized = True
            return result
        except asyncio.CancelledError:
            raise
        except AIError:
            raise
        except Exception as error:
            from sqlalchemy.exc import (
                DataError,
                DBAPIError,
                IntegrityError,
                InterfaceError,
                OperationalError,
                ProgrammingError,
                SQLAlchemyError,
            )
            from sqlalchemy.exc import (
                TimeoutError as SqlAlchemyTimeoutError,
            )

            constraint = None
            if isinstance(error, IntegrityError):
                violation = self._context.dialect.classify_integrity_error(error)
                if violation is IntegrityViolationKind.UNIQUE_CONFLICT and self._context.dialect.name == "sqlite":
                    constraint = _sqlite_unique_constraint(self._metadata, error.orig)
                code = (
                    ErrorCode.STORAGE_CONFLICT
                    if violation is IntegrityViolationKind.UNIQUE_CONFLICT
                    else ErrorCode.INTERNAL_ERROR
                )
                reason = f"sql_integrity_{violation.value}"
            elif isinstance(error, ProgrammingError):
                code, reason = ErrorCode.INTERNAL_ERROR, "sql_programming_error"
            elif isinstance(error, DataError):
                code, reason = ErrorCode.INTERNAL_ERROR, "sql_data_error"
            elif isinstance(error, SqlAlchemyTimeoutError):
                code, reason = ErrorCode.STORAGE_UNAVAILABLE, "sqlalchemy_timeout"
            elif isinstance(error, InterfaceError):
                code, reason = ErrorCode.STORAGE_UNAVAILABLE, "sql_interface_error"
            elif isinstance(error, OperationalError):
                code, reason = ErrorCode.STORAGE_UNAVAILABLE, "sql_operational_error"
            elif isinstance(error, DBAPIError):
                if error.connection_invalidated is True:
                    code, reason = ErrorCode.STORAGE_UNAVAILABLE, "sql_connection_invalidated"
                else:
                    code, reason = ErrorCode.INTERNAL_ERROR, "sql_driver_error"
            elif isinstance(error, SQLAlchemyError):
                code, reason = ErrorCode.INTERNAL_ERROR, "sqlalchemy_error"
            else:
                code, reason = ErrorCode.INTERNAL_ERROR, "unexpected_mutation_error"

            if not isinstance(error, (SQLAlchemyError, TimeoutError)):
                frame = error.__traceback__
                while frame is not None and frame.tb_next is not None:
                    frame = frame.tb_next
                location = (
                    "unknown" if frame is None else
                    f"{frame.tb_frame.f_globals.get('__name__', '?')}:"
                    f"{frame.tb_frame.f_code.co_name}:{frame.tb_lineno}"
                )
                _logger.error(
                    "SQL Runtime storage mutation error mapped: error_type=%s code=%s at=%s",
                    type(error).__name__, code.value, location,
                )
            details: dict[str, str | list[str]] = {"phase": "runtime_storage_sql_mutation", "reason": reason}
            if constraint is not None:
                table, columns = constraint
                details.update(table=table, constraint_columns=list(columns))
                _logger.error(
                    "SQLite Runtime state mutation unique conflict: table=%s constraint_columns=%s correlation_id=%r",
                    table, ",".join(columns), current_error_log_id(),
                )
            raise AIError(
                code,
                retryable=False if code is ErrorCode.INTERNAL_ERROR else None,
                safe_details=details,
            ) from error
        finally:
            if lock is not None:
                lock.release()
            try:
                for store in members:
                    if confirmed and store not in changed:
                        continue
                    previous = await store._reads.invalidate()
                    # A delayed source return must not acquire a newer capture boundary.
                    if confirmed and previous is capture_tokens.get(store):
                        for record in captures.get(store, ()):
                            store._reads.publish_record(record, captured_at=captured_at)
            finally:
                for observer in (observers if confirmed else (*aborted_observers, *observers)):
                    try:
                        observer(confirmed)
                    except Exception:
                        # Cache maintenance cannot change the durable commit outcome.
                        _logger.warning("SQL mutation observer failed", exc_info=True)
                observers.clear()

    @asynccontextmanager
    async def _session(self, *, domain: str = "runtime.state.group.read"):
        session = self._context.sessions()
        try:
            yield session
        finally:
            with self._context.observe_failure(domain, "close"):
                await session.close()

    def _ensure_member(self, store: "SqlStateStore") -> None:
        if store.storage_group is not self:
            raise RuntimeError("store does not belong to this StateStorageGroup")
        if store._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if not store._initialized:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "sql_state", "reason": "partition_not_initialized"},
            )
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if not self._initialized:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "sql_state", "reason": "storage_group_not_initialized"},
            )


def _sqlite_unique_constraint(
    metadata: "MetaData", original: BaseException,
) -> tuple[str, tuple[str, ...]] | None:
    from sqlalchemy import UniqueConstraint

    if (not isinstance(original, sqlite3.IntegrityError)
            or getattr(original, "sqlite_errorcode", None) != sqlite3.SQLITE_CONSTRAINT_UNIQUE):
        return None
    prefix = "UNIQUE constraint failed: "
    detail = str(original)
    if not detail.startswith(prefix):
        return None
    columns = tuple(detail[len(prefix):].split(", "))
    table = metadata.tables.get(columns[0].partition(".")[0])
    if table is None:
        return None
    # Report only identifiers defined by the owned schema, never driver text.
    for constraint in table.constraints:
        if isinstance(constraint, UniqueConstraint):
            names = tuple(column.name for column in constraint.columns)
            if columns == tuple(f"{table.name}.{name}" for name in names):
                return table.name, names
    return None


class SqlStateStore:
    """Optimistic SQL StateStore backed by the five primitive tables.

    Standalone native owners opt into ``native_content_index`` after explicit
    provisioning. Stores sharing a group use that group's owner declaration.
    """

    def __init__(
        self,
        engine: "AsyncEngine",
        *,
        metadata: "MetaData | None" = None,
        context: "SqlStorageContext | None" = None,
        runtime_domain: PersistenceDomain | str = PersistenceDomain.CONVERSATION,
        group: SqlStateStorageGroup | None = None,
        cache: CacheBackend | None = None,
        store_key: bytes | None = None,
        native_content_index: bool = False,
    ) -> None:
        resolved_context = context or create_sql_storage_context(engine)
        self._metadata = (
            metadata
            if metadata is not None
            else build_runtime_sql_metadata(frozenset({PersistenceDomain.CONVERSATION}))
        )
        self._runtime_domain = runtime_domain
        self._turn_scope: "TurnScopeIdentity | None" = None
        self._store_key = standalone_store_key(self.partition) if store_key is None else validate_store_key(store_key)
        self._owns_group = group is None
        self._storage_group = group or SqlStateStorageGroup(
            resolved_context,
            self._metadata,
            owns_context=context is None,
            native_content_index=native_content_index,
        )
        self._close_lock = asyncio.Lock()
        self._closed = False
        self._initialized = False
        self._reads = StateRecordCache(self, cache, scope=f"sql:{self._store_key.hex()}")
        self._content_dependencies: tuple[StateStore, ...] = ()
        self._storage_group.add_member(self)

    @property
    def content_dependencies(self) -> tuple[StateStore, ...]:
        return self._content_dependencies

    def bind_content_dependency(self, source: StateStore) -> None:
        if source.storage_group is not self.storage_group:
            raise ValueError("content dependency must share its owning group")
        if active_state_scope() is not None:
            raise StateTransactionNestingError("content dependency must be bound before transaction entry")
        if source is not self and source not in self._content_dependencies:
            self._content_dependencies = (*self._content_dependencies, source)

    @property
    def record_cache_enabled(self) -> bool:
        """Report the configured ordinary-read policy, without owning new state."""
        return self._reads.enabled

    @property
    def context(self) -> SqlStorageContext:
        return self._storage_group.context

    @property
    def storage_group(self) -> StateStorageGroup:
        return self._storage_group

    @property
    def runtime_domain(self) -> PersistenceDomain | str:
        return self._runtime_domain

    @property
    def partition(self) -> str:
        return self._runtime_domain.value if isinstance(self._runtime_domain, PersistenceDomain) else self._runtime_domain

    @property
    def store_key(self) -> bytes:
        return self._store_key

    async def initialize(self) -> None:
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        await self._storage_group.initialize()
        self._initialized = True

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            try:
                await self._reads.close()
                if self._owns_group:
                    await self._storage_group.close()
            except BaseException:
                self._closed = False
                raise
            self._initialized = False

    async def read_record(self, key: bytes) -> StoredRecord | None:
        """Read ordinary committed metadata with bounded cache freshness."""
        self._storage_group._ensure_member(self)
        return await self._reads.read_record(key)

    async def read_records(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredRecord]:
        """Read ordinary metadata; explicit transaction scopes stay source-only."""
        self._storage_group._ensure_member(self)
        return await self._reads.read_records(keys)

    async def refresh_records(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredRecord]:
        """Refresh an ordinary batch without changing authoritative read scopes."""
        self._storage_group._ensure_member(self)
        return await self._reads.refresh_records(keys)

    async def read(self, fn: StateCallback[ValueT]) -> ValueT:
        self._ensure_ready()
        active = active_state_transaction(self)
        if active is not None:
            return await fn(active)
        return await self._storage_group.read(self, fn)

    async def mutate(self, fn: StateCallback[ValueT]) -> ValueT:
        self._ensure_ready()
        active = active_state_transaction(self, writable=True)
        if active is not None:
            return await fn(active)
        return await self._storage_group.mutate(
            (self,), lambda group: fn(group.transaction(self))
        )

    def bind_runtime_turn_scope(self, scope: "TurnScopeIdentity") -> None:
        """Freeze the sole typed scope of this physical execution partition."""
        from ._turn_sql_schema import RUNTIME_TURN_SCOPE
        from .state import state_store_key

        if self._turn_scope == scope:
            return
        if (self._turn_scope is not None or scope.scope != RUNTIME_TURN_SCOPE
                or self._store_key != state_store_key(scope.namespace, scope.tenant_id, "execution")):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        self._turn_scope = scope

    def _turn_transaction(self) -> "_SqlTransaction":
        active = active_state_scope()
        if active is None or not isinstance(active.record_reader, _SqlGroupTransaction):
            raise StateTransactionNestingError("turn operations require an active SQL storage boundary")
        return active.record_reader.transaction(self)

    async def validate_integrity(self) -> None:
        self._ensure_ready()
        record_cursor: RecordScanCursor | None = None
        while True:
            records = await self.read(
                lambda transaction, cursor=record_cursor: transaction.scan_records_page(
                    after=cursor,
                    limit=_MAINTENANCE_PAGE_SIZE,
                )
            )
            if not records:
                break
            last = records[-1]
            record_cursor = RecordScanCursor(last.kind, last.key)

        async with self._storage_group._session() as session:
            transaction = _SqlTransaction(
                session,
                self._metadata,
                self.context,
                self._store_key,
            )
            from sqlalchemy import and_, select

            records = record_owner_rows(self._metadata)
            facts = transaction._table("ai_state_facts")
            sequences = transaction._table("ai_state_counters")
            sequence_rows = (
                (
                    await transaction._execute(
                        select(sequences.c.stream_key, sequences.c.stream_locator, sequences.c.value).where(
                            sequences.c.store_key == transaction._store_key
                        )
                    )
                )
                .mappings()
                .all()
            )
            for row in sequence_rows:
                _sql_rows._validate_locators(row, "stream_key")
                _sql_rows._row_stream_key(row["stream_key"])
                _row_nonnegative_int(row["value"])
            possible_orphan_keys = (await transaction._execute(
                select(facts.c.owner_key).distinct()
                .select_from(
                    facts.outerjoin(
                        records,
                        and_(
                            facts.c.owner_locator == records.c.key_locator,
                            facts.c.owner_key == records.c.key,
                            records.c.store_key == transaction._store_key,
                        ),
                    )
                )
                .where(
                    facts.c.store_key == transaction._store_key,
                    records.c.id.is_(None),
                )
            )).scalars().all()
            missing_owners = await transaction.get_records(tuple(possible_orphan_keys))
            orphan_fact = next((key for key in possible_orphan_keys if key not in missing_owners), None)
            if orphan_fact is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "fact_owner_missing"},
                )

        fact_cursor: FactScanCursor | None = None
        previous_stream: bytes | None = None
        previous_sequence: int | None = None
        while True:
            values = await self.read(
                lambda transaction, cursor=fact_cursor: transaction.scan_facts_page(
                    after=cursor,
                    limit=_MAINTENANCE_PAGE_SIZE,
                )
            )
            if not values:
                break
            for value in values:
                if value.stream_key != previous_stream:
                    if value.sequence != 1:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "sql", "reason": "fact_sequence_must_start_at_one"},
                        )
                elif (
                    previous_sequence is None or value.sequence != previous_sequence + 1
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "fact_sequence_gap"},
                    )
                previous_stream = value.stream_key
                previous_sequence = value.sequence
            last = values[-1]
            fact_cursor = FactScanCursor(last.stream_key, last.sequence)

        operation_cursor: OperationScanCursor | None = None
        while True:
            values = await self.read(
                lambda transaction, cursor=operation_cursor: (
                    transaction.scan_operations_page(
                        after=cursor,
                        limit=_MAINTENANCE_PAGE_SIZE,
                    )
                )
            )
            if not values:
                break
            operation_cursor = OperationScanCursor(values[-1].key)
        _logger.info("SQL StateStore integrity validated")

    def _ensure_ready(self) -> None:
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if not self._initialized:
            raise AIError(
                ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                safe_details={"phase": "sql_state", "reason": "storage_group_not_initialized"},
            )


__all__ = ["SqlStateStorageGroup", "SqlStateStore"]


