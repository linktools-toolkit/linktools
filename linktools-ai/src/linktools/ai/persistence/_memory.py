#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-memory Runtime StateStore and storage-group lifecycle."""

import asyncio
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TypeVar
from uuid import uuid4

from linktools.core import environ

from ..storage import CacheBackend
from ..errors import AIError, ErrorCode
from ..storage import InMemoryObjectStore
from ._memory_transaction import _MemoryTransaction, _validate_transaction_integrity
from ._record_cache import StateRecordCache
from ._record_owner import RECORD_OWNER_TABLES, record_owner_table
from .state import StateStore, state_content_members
from .state import (
    StateCallback,
    StateGroupCallback,
    StateStorageGroup,
    StateTransaction,
    StateTransactionNestingError,
    StoredFact,
    StoredOperation,
    StoredRecord,
    STATE_GROUP_ARCHIVE_KEY,
    active_state_group_transaction,
    active_state_scope,
    active_state_transaction,
    bind_state_scope,
    reset_state_transaction,
    validate_store_key,
)

ValueT = TypeVar("ValueT")
_logger = environ.get_logger("ai.runtime.state.memory")


@dataclass(frozen=True, slots=True)
class _MemoryRunAdmission:
    record: StoredRecord
    counters: tuple[int | None, ...] = (None, None, None)


class _MemoryRunCounterView(Mapping[bytes, tuple[int | None, ...]]):
    def __init__(self, admissions: Mapping[bytes, _MemoryRunAdmission]) -> None:
        self._admissions = admissions

    def __getitem__(self, key: bytes) -> tuple[int | None, ...]:
        return self._admissions[key].counters

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._admissions)

    def __len__(self) -> int:
        return len(self._admissions)


class _MemoryRecordOwners(MutableMapping[bytes, StoredRecord]):
    """One transactional view over disjoint physical in-memory owners."""

    def __init__(self, owners: Mapping[str, dict[bytes, StoredRecord]], *, archive: bool = False) -> None:
        self._owners = {name: values for name, values in owners.items() if name != "ai_step_run_admissions"}
        self.run_admissions: dict[bytes, _MemoryRunAdmission] = {}
        self.run_counter_values = _MemoryRunCounterView(self.run_admissions)
        self._archive = archive
        self.payload_rows: dict[tuple[bytes, str], dict[str, object]] = {}

    def validate(self, record: StoredRecord) -> None:
        if self._archive and record_owner_table(record.key, store_key=STATE_GROUP_ARCHIVE_KEY) == "ai_messages":
            from ._step_payload_owner import payload_record_values
            payload_record_values(record)

    def __getitem__(self, key: bytes) -> StoredRecord:
        if record_owner_table(key) == "ai_step_run_admissions":
            return self.run_admissions[key].record
        if self._archive and record_owner_table(key, store_key=STATE_GROUP_ARCHIVE_KEY) == "ai_messages":
            from ._step_payload_owner import payload_address, payload_record_from_row
            return payload_record_from_row(self.payload_rows[payload_address(key)])
        return self._owners[record_owner_table(key)][key]

    def __setitem__(self, key: bytes, value: StoredRecord) -> None:
        if record_owner_table(key) == "ai_step_run_admissions":
            previous = self.run_admissions.get(key)
            self.run_admissions[key] = (_MemoryRunAdmission(value) if previous is None else replace(previous, record=value))
            return
        if self._archive and record_owner_table(key, store_key=STATE_GROUP_ARCHIVE_KEY) == "ai_messages":
            from ._step_payload_owner import payload_address, payload_record_values
            self.payload_rows[payload_address(key)] = payload_record_values(value)
            return
        self._owners[record_owner_table(key)][key] = value

    def __delitem__(self, key: bytes) -> None:
        if record_owner_table(key) == "ai_step_run_admissions":
            del self.run_admissions[key]
            return
        if self._archive and record_owner_table(key, store_key=STATE_GROUP_ARCHIVE_KEY) == "ai_messages":
            from ._step_payload_owner import payload_address
            del self.payload_rows[payload_address(key)]
            return
        del self._owners[record_owner_table(key)][key]

    def __iter__(self) -> Iterator[bytes]:
        from ._step_payload_owner import payload_record_from_row
        for owner in self._owners.values():
            yield from owner
        yield from self.run_admissions
        yield from (payload_record_from_row(row).key for row in self.payload_rows.values())

    def iter_records(self) -> Iterator[StoredRecord]:
        """Scan physical owners once without routing every known key again."""
        from ._step_payload_owner import payload_record_from_row
        for owner in self._owners.values():
            yield from owner.values()
        yield from (entry.record for entry in self.run_admissions.values())
        for row in self.payload_rows.values():
            yield payload_record_from_row(row)

    def __len__(self) -> int:
        return sum(map(len, self._owners.values())) + len(self.run_admissions) + len(self.payload_rows)


class _MemoryGroupTransaction:
    def __init__(
        self,
        group: "InMemoryStateStorageGroup",
        transactions: Mapping["InMemoryStateStore", StateTransaction],
    ) -> None:
        self._group = group
        self._transactions = transactions

    def transaction(self, store: "InMemoryStateStore") -> StateTransaction:
        if store.storage_group is not self._group:
            raise RuntimeError("store does not belong to this StateStorageGroup")
        try:
            return self._transactions[store]
        except KeyError as error:
            raise RuntimeError(
                "store was not enlisted in the StateStorageGroup transaction"
            ) from error


class InMemoryStateStorageGroup:
    """Atomic group coordinator for independent in-memory logical stores."""

    def __init__(self, *, read_only: bool = False, archive_cache: CacheBackend | None = None) -> None:
        self._lock = asyncio.Lock()
        self._read_only = read_only
        self._archive_cache = archive_cache
        self._members: list[InMemoryStateStore] = []
        self._archive: tuple[str, InMemoryStateStore] | None = None
        self._partitions: dict[bytes, InMemoryStateStore] = {}
        self._archive_objects = InMemoryObjectStore()
        self._closing = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    @property
    def archive_objects(self) -> InMemoryObjectStore:
        return self._archive_objects

    async def open_partition(
        self, key: bytes, *, create: bool = False,
    ) -> "InMemoryStateStore | None":
        validate_store_key(key)
        if active_state_scope() is not None:
            raise StateTransactionNestingError("open_partition must run outside a state callback")
        if self._closing:
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        if create and self._read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY, safe_details={})
        async with self._lock:
            if self._closing:
                raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
            store = self._partitions.get(key)
            if store is None and create:
                store = InMemoryStateStore(self, store_key=key)
                await store.initialize()
                self._partitions[key] = store
            return store

    @property
    def opened_archive(self) -> tuple[str, "InMemoryStateStore"] | None:
        return self._archive

    async def open_archive(
        self, *, create: bool = False,
    ) -> tuple[str, "InMemoryStateStore"] | None:
        if self._closing:
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        if active_state_scope() is not None:
            raise StateTransactionNestingError("open_archive must run outside a state callback")
        if create and self._read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY, safe_details={})
        if self._archive is None and create:
            store = InMemoryStateStore(self, archive=True, cache=self._archive_cache, store_key=STATE_GROUP_ARCHIVE_KEY)
            await store.initialize()
            self._archive = (uuid4().hex, store)
        return self._archive

    async def scan_stores(self) -> tuple["InMemoryStateStore", ...]:
        if self._closing:
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        return tuple(self._members)

    async def close(self) -> None:
        """Drain accepted callbacks and close only the group-owned archive handle."""
        if active_state_scope() is not None:
            raise StateTransactionNestingError("close must run outside a state callback")
        if self._close_task is None:
            self._closing = True
            self._close_task = asyncio.create_task(self._close_owned(), name="memory-state-group-close")
        await asyncio.shield(self._close_task)

    async def _close_owned(self) -> None:
        async with self._lock:
            self._closed = True
        if self._archive is not None:
            await self._archive[1].close()
        for store in self._partitions.values():
            await store.close()


    def add_member(self, store: "InMemoryStateStore") -> None:
        if self._closing:
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        if store not in self._members:
            self._members.append(store)

    async def read(
        self,
        store: "InMemoryStateStore",
        fn: StateCallback[ValueT],
    ) -> ValueT:
        return await self.read_many(
            (store,), lambda group: fn(group.transaction(store))
        )

    async def read_many(
        self,
        stores: Sequence["InMemoryStateStore"],
        fn: StateGroupCallback[ValueT],
    ) -> ValueT:
        members = state_content_members((*stores, *((self._archive[1],) if self._archive else ())))
        if not stores:
            raise ValueError("StateStorageGroup read requires a store")
        for store in members:
            self._ensure_member(store)
        active = active_state_transaction(members[0])
        if active is not None:
            return await fn(active_state_group_transaction(self, members, writable=False))
        async with self._lock:
            transaction_now = datetime.now(timezone.utc)
            transactions = {
                store: self._transaction(store, now=transaction_now)
                for store in members
            }
            token = bind_state_scope(self, transactions, writable=False)
            try:
                return await fn(active_state_group_transaction(self, members, writable=False))
            finally:
                reset_state_transaction(token)

    async def mutate(
        self,
        stores: Sequence["InMemoryStateStore"],
        fn: StateGroupCallback[ValueT],
    ) -> ValueT:
        if self._read_only:
            raise AIError(ErrorCode.STORAGE_READ_ONLY, safe_details={})
        members = state_content_members((*stores, *((self._archive[1],) if self._archive else ())))
        if not stores:
            raise ValueError("StateStorageGroup mutation requires a store")
        for store in members:
            self._ensure_member(store)
        active = active_state_transaction(members[0], writable=True)
        if active is not None:
            group_transaction = active_state_group_transaction(self, members)
            return await fn(group_transaction)
        async with self._lock:
            transaction_now = datetime.now(timezone.utc)
            transactions = {
                store: self._transaction(store, now=transaction_now)
                for store in members
            }
            group_transaction = _MemoryGroupTransaction(self, transactions)
            token = bind_state_scope(self, transactions)
            committed = False
            try:
                result = await fn(group_transaction)
                for transaction in transactions.values():
                    if transaction.mutation_error is not None:
                        raise transaction.mutation_error
                for store, transaction in transactions.items():
                    store._apply_transaction(transaction)
                committed = True
                _logger.debug(
                    "state storage group committed: backend=memory stores=%s",
                    len(transactions),
                )
                return result
            finally:
                reset_state_transaction(token)
                for transaction in transactions.values():
                    for observer in transaction.mutation_observers:
                        try:
                            observer(committed)
                        except Exception:
                            _logger.warning("Memory mutation observer failed", exc_info=True)
                    transaction.mutation_observers.clear()
                for store in members:
                    await store._reads.invalidate()

    def _transaction(
        self,
        store: "InMemoryStateStore",
        *,
        now: datetime | None = None,
    ) -> _MemoryTransaction:
        return _MemoryTransaction(
            store._record_owners,
            store._sequences,
            store._facts,
            store._operations,
            store._operation_streams,
            now=now,
            validate_record=store._record_owners.validate,
            record_values=store._record_owners.iter_records,
            run_counters=store._record_owners.run_counter_values,
            store_key=store._store_key,
        )

    def _ensure_member(self, store: "InMemoryStateStore") -> None:
        if self._closed or (self._closing and active_state_transaction(store) is None):
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        if store.storage_group is not self:
            raise RuntimeError("store does not belong to this StateStorageGroup")
        store._ensure_ready()


class InMemoryStateStore:
    """Atomic process-local StateStore used by tests and volatile routes."""

    def __init__(self, group: InMemoryStateStorageGroup | None = None, *, cache: CacheBackend | None = None, archive: bool = False, store_key: bytes | None = None) -> None:
        self._store_key = b"" if store_key is None else validate_store_key(store_key)
        owners: dict[str, dict[bytes, StoredRecord]] = {name: {} for name in RECORD_OWNER_TABLES}
        self._records = owners["ai_state_records"]
        self._step_tool_operations = owners["ai_step_tool_operations"]
        self._record_owners = _MemoryRecordOwners(owners, archive=archive)
        self._step_run_admissions = self._record_owners.run_admissions
        self._sequences: dict[bytes, int] = {}
        self._facts: dict[tuple[bytes, int], StoredFact] = {}
        self._operations: dict[bytes, StoredOperation] = {}
        self._operation_streams: dict[bytes, dict[int, bytes]] = {}
        self._lock = asyncio.Lock()
        self._closed = False
        self._initialized = False
        self._reads = StateRecordCache(self, cache, scope=f"memory:{uuid4().hex}")
        self._storage_group = group or InMemoryStateStorageGroup()
        self._content_dependencies: tuple[StateStore, ...] = ()
        self._storage_group.add_member(self)

    @property
    def record_cache_enabled(self) -> bool:
        """Whether ordinary record observations use the bounded cache."""
        return self._reads.enabled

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
    def storage_group(self) -> StateStorageGroup:
        return self._storage_group

    async def initialize(self) -> None:
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        self._initialized = True
        _logger.debug("memory StateStore initialized")

    async def close(self) -> None:
        self._closed = True
        self._initialized = False
        await self._reads.close()
        _logger.debug("memory StateStore closed")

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
            (self,),
            lambda group: fn(group.transaction(self)),
        )

    async def validate_integrity(self) -> None:
        self._ensure_ready()

        async def check(transaction: StateTransaction) -> None:
            await _validate_transaction_integrity(transaction)

        await self.read(check)

    def _ensure_ready(self) -> None:
        if self._closed:
            raise AIError(ErrorCode.STORAGE_CLOSED, safe_details={})
        if not self._initialized:
            raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, safe_details={})

    def _apply_transaction(self, transaction: _MemoryTransaction) -> None:
        transaction.records.apply_to(self._record_owners)
        if transaction.run_counters is not None:
            for key, counters in transaction.run_counters.changes().items():
                entry = self._step_run_admissions.get(key)
                if entry is not None:
                    self._step_run_admissions[key] = replace(entry, counters=counters)
        transaction.sequences.apply_to(self._sequences)
        transaction.facts.apply_to(self._facts)
        transaction.operations.apply_to(self._operations)
        for stream, changes in transaction.operation_stream_changes.items():
            values = self._operation_streams.setdefault(stream, {})
            for sequence, key in changes.items():
                if key is None:
                    values.pop(sequence, None)
                else:
                    values[sequence] = key
            if not values:
                self._operation_streams.pop(stream, None)


__all__ = ["InMemoryStateStorageGroup", "InMemoryStateStore"]
