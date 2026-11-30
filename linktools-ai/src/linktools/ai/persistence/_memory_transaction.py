#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-memory StateTransaction implementation."""

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import Generic, TypeVar

from ..core import canonical_json_bytes, validate_resource_id
from ..errors import AIError, ErrorCode
from ._run_counters import RUN_COUNTER_COLUMNS, run_counter_address, run_counter_streams
from .state import (
    RecordLeaseTransition, FactQuery, active_state_scope, is_active_state_transaction, StateTransactionNestingError,
    FactScanCursor,
    OperationQuery,
    OperationScanCursor,
    RecordQuery,
    RecordReplacement,
    RecordScanCursor,
    StateTransaction,
    StoredFact,
    StoredOperation,
    StoredRecord,
    validate_stream_key,
    validate_relation_key,
    validate_operation_replacement,
    validate_record_identity,
    validate_record_key,
    validate_record_replacement,
)

KeyT = TypeVar("KeyT")
MapValueT = TypeVar("MapValueT")


class _MemoryOverlay(Generic[KeyT, MapValueT], MutableMapping[KeyT, MapValueT]):  # noqa: PYI059
    def __init__(self, base: Mapping[KeyT, MapValueT], *, validate: Callable[[MapValueT], None] | None = None) -> None:
        self._base = base
        self._validate = validate
        self._changes: dict[KeyT, MapValueT] = {}
        self._deleted: set[KeyT] = set()

    def __getitem__(self, key: KeyT) -> MapValueT:
        if key in self._changes:
            return self._changes[key]
        if key in self._deleted:
            raise KeyError(key)
        return self._base[key]

    def __setitem__(self, key: KeyT, value: MapValueT) -> None:
        if self._validate is not None:
            self._validate(value)
        self._deleted.discard(key)
        self._changes[key] = value

    def __delitem__(self, key: KeyT) -> None:
        if key not in self:
            raise KeyError(key)
        self._changes.pop(key, None)
        self._deleted.add(key)

    def __iter__(self) -> Iterator[KeyT]:
        keys = set(self._base) | set(self._changes)
        return iter(keys - self._deleted)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def changes(self) -> Mapping[KeyT, MapValueT]:
        return self._changes

    def deleted(self) -> frozenset[KeyT]:
        return frozenset(self._deleted)

    def apply_to(self, target: MutableMapping[KeyT, MapValueT]) -> None:
        for key in self._deleted:
            target.pop(key, None)
        target.update(self._changes)


class _MemoryTransaction:
    def __init__(
        self,
        records: Mapping[bytes, StoredRecord],
        sequences: Mapping[bytes, int],
        facts: Mapping[tuple[bytes, int], StoredFact],
        operations: Mapping[bytes, StoredOperation],
        operation_streams: Mapping[bytes, Mapping[int, bytes]],
        *,
        now: datetime | None = None,
        validate_record: Callable[[StoredRecord], None] = validate_record_identity,
        record_values: Callable[[], Iterator[StoredRecord]] | None = None,
        run_counters: Mapping[bytes, tuple[int | None, ...]] | None = None,
        store_key: bytes = b"",
    ) -> None:
        self._store_key = store_key
        self._validate_record = validate_record
        self._record_values = record_values
        self.records = _MemoryOverlay(records, validate=validate_record)
        self.sequences = _MemoryOverlay(sequences)
        self.run_counters = None if run_counters is None else _MemoryOverlay(run_counters)
        self.facts = _MemoryOverlay(facts)
        self.operations = _MemoryOverlay(operations)
        self._operation_streams = operation_streams
        self.operation_stream_changes: dict[bytes, dict[int, bytes | None]] = {}
        self.guarded_record_keys: set[bytes] = set()
        self._now = now
        self.mutation_error: BaseException | None = None
        self.mutation_observers: list[Callable[[bool], None]] = []

    def observe_mutation(self, callback: Callable[[bool], None]) -> None:
        scope = active_state_scope()
        if not is_active_state_transaction(self) or scope is None or not scope.writable:
            raise StateTransactionNestingError("commit observer requires its active writable boundary")
        self.mutation_observers.append(callback)

    async def now(self) -> datetime:
        if self._now is None:
            self._now = datetime.now(timezone.utc)
        return self._now

    async def validate_integrity(self) -> None:
        await _validate_transaction_integrity(self)

    async def get_record(self, key: bytes) -> StoredRecord | None:
        return self.records.get(validate_record_key(key))

    async def get_records(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredRecord]:
        keys = tuple(validate_record_key(key) for key in keys)
        return {key: self.records[key] for key in keys if key in self.records}

    async def insert_record(self, record: StoredRecord) -> None:
        await self.insert_records((record,))

    async def insert_records(self, records: Sequence[StoredRecord]) -> None:
        values = tuple(records)
        keys = [record.key for record in values]
        if len(keys) != len(set(keys)):
            raise ValueError("insert_records contains duplicate keys")
        ordered = tuple(sorted(values, key=lambda value: value.key))
        for record in ordered:
            validate_record_identity(record)
            self._validate_record(record)
            if record.key in self.records:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        for record in ordered:
            self.records[record.key] = record
            self.guarded_record_keys.add(record.key)

    async def insert_immutable_records(self, records: Sequence[StoredRecord]) -> None:
        from ._record_owner import record_owner_table
        values = tuple(records)
        payload_keys = {record.key for record in values
                        if record_owner_table(record.key, store_key=self._store_key) == "ai_messages"}
        try:
            if len({record.key for record in values}) != len(values):
                raise ValueError("insert_immutable_records contains duplicate keys")
            for record in values:
                validate_record_identity(record)
                self._validate_record(record)
                current = self.records.get(record.key)
                if current is not None and record.key not in payload_keys and (
                    replace(current, data={}) != replace(record, data={})
                    or canonical_json_bytes(dict(current.data)) != canonical_json_bytes(dict(record.data))
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "memory_transaction", "reason": "immutable_record_mismatch"},
                    )
            for record in values:
                if record.key not in payload_keys or record.key not in self.records:
                    self.records[record.key] = record
                    self.guarded_record_keys.add(record.key)
        except BaseException as error:
            if self.mutation_error is None:
                self.mutation_error = error
            raise

    async def guard_record(
        self, key: bytes, *, expected_storage_revision: int,
    ) -> StoredRecord | None:
        revision = await self.guard_record_revision(key, expected_storage_revision=expected_storage_revision)
        return None if revision is None else await self.get_record(key)

    async def guard_record_revision(
        self, key: bytes, *, expected_storage_revision: int,
    ) -> int | None:
        if (
            isinstance(expected_storage_revision, bool)
            or not isinstance(expected_storage_revision, int)
            or expected_storage_revision < 0
        ):
            raise ValueError("expected_storage_revision must be a non-negative integer")
        current = self.records.get(key)
        if current is None:
            return None
        if key in self.guarded_record_keys:
            return current.storage_revision
        if current.storage_revision != expected_storage_revision:
            return None
        revision = expected_storage_revision + 1
        self.records[key] = replace(current, storage_revision=revision)
        self.guarded_record_keys.add(key)
        return revision

    async def replace_record(
        self,
        record: StoredRecord,
        *,
        expected_storage_revision: int,
    ) -> bool:
        try:
            await self.replace_records((RecordReplacement(record, expected_storage_revision),))
        except AIError as error:
            if error.code is ErrorCode.STORAGE_CONFLICT:
                return False
            raise
        return True

    async def replace_records(self, replacements: Sequence[RecordReplacement]) -> None:
        values = tuple(replacements)
        keys = [replacement.record.key for replacement in values]
        if len(keys) != len(set(keys)):
            raise ValueError("replace_records contains duplicate keys")
        candidates: list[StoredRecord] = []
        ordered = sorted(values, key=lambda value: value.record.key)
        for replacement in ordered:
            validate_record_identity(replacement.record)
            self._validate_record(replacement.record)
            if replacement.record.storage_revision != replacement.expected_storage_revision + 1:
                raise ValueError("replacement must increment storage_revision exactly once")
        try:
            for replacement in ordered:
                current = self.records.get(replacement.record.key)
                if current is None or current.storage_revision != replacement.expected_storage_revision:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                validate_record_replacement(current, replacement.record)
                candidates.append(replacement.record)
        except (AIError, ValueError) as error:
            if len(values) > 1 and self.mutation_error is None:
                self.mutation_error = error
            raise
        for record in candidates:
            self.records[record.key] = record
            self.guarded_record_keys.add(record.key)

    async def transition_record_lease(
        self,
        key: bytes,
        *,
        expected_storage_revision: int,
        transition: RecordLeaseTransition,
    ) -> StoredRecord | None:
        if (isinstance(expected_storage_revision, bool)
                or not isinstance(expected_storage_revision, int)
                or expected_storage_revision < 0):
            raise ValueError("expected_storage_revision must be a non-negative integer")
        current = await self.get_record(key)
        if current is None or current.storage_revision != expected_storage_revision:
            return None
        candidate = transition.apply(current, datetime.now(timezone.utc))
        if candidate is None:
            return None
        if transition.operation in ("guard", "guard_available"):
            self.records[key] = candidate
            self.guarded_record_keys.add(key)
            return candidate
        if not await self.update_record_lease(
            key, expected_storage_revision=expected_storage_revision,
            lease_owner=candidate.lease_owner, lease_fence=candidate.lease_fence,
            lease_expires_at=candidate.lease_expires_at,
        ):
            return None
        return candidate

    async def update_record_lease(
        self,
        key: bytes,
        *,
        expected_storage_revision: int,
        lease_owner: str | None,
        lease_fence: int,
        lease_expires_at: datetime | None,
    ) -> bool:
        if (
            isinstance(expected_storage_revision, bool)
            or not isinstance(expected_storage_revision, int)
            or expected_storage_revision < 0
            or isinstance(lease_fence, bool)
            or not isinstance(lease_fence, int)
            or lease_fence < 0
        ):
            raise ValueError("record lease integer fields are invalid")
        current = self.records.get(key)
        if current is None or current.storage_revision != expected_storage_revision:
            return False
        if lease_expires_at is not None and lease_expires_at.tzinfo is None:
            raise ValueError("record lease is invalid")
        self.records[key] = replace(
            current,
            storage_revision=expected_storage_revision + 1,
            lease_owner=lease_owner,
            lease_fence=lease_fence,
            lease_expires_at=lease_expires_at,
        )
        self.guarded_record_keys.add(key)
        return True

    async def delete_record(
        self,
        key: bytes,
        *,
        expected_storage_revision: int | None = None,
    ) -> bool:
        if expected_storage_revision is not None and (
            isinstance(expected_storage_revision, bool)
            or not isinstance(expected_storage_revision, int)
            or expected_storage_revision < 0
        ):
            raise ValueError("expected_storage_revision must be a non-negative integer or None")
        current = self.records.get(key)
        if current is None:
            return False
        expected = (
            current.storage_revision
            if expected_storage_revision is None
            else expected_storage_revision
        )
        guarded = await self.guard_record(key, expected_storage_revision=expected)
        if guarded is None:
            return False
        self._delete_record_owners(frozenset((key,)))
        return True

    async def delete_records(self, keys: Sequence[bytes]) -> None:
        records = await self.get_records(tuple(dict.fromkeys(keys)))
        for key, record in records.items():
            if await self.guard_record(key, expected_storage_revision=record.storage_revision) is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._delete_record_owners(frozenset(records))

    def _delete_record_owners(self, keys: frozenset[bytes]) -> None:
        if not keys:
            return
        for fact_key, fact in tuple(self.facts.items()):
            if fact.owner_key in keys:
                del self.facts[fact_key]
        for key in keys:
            del self.records[key]
            if self.run_counters is not None and run_counter_streams(key, store_key=self._store_key):
                self.run_counters[key] = (None, None, None)
            self.guarded_record_keys.discard(key)

    def _iter_records(self) -> Iterator[StoredRecord]:
        if self._record_values is None:
            yield from self.records.values()
            return
        changes = self.records.changes()
        deleted = self.records.deleted()
        for record in self._record_values():
            if record.key not in changes and record.key not in deleted:
                yield record
        yield from changes.values()

    async def read_record_subjects(
        self, *, scope_key: bytes, kind: str, subject_ids: Sequence[str],
    ) -> tuple[StoredRecord, ...]:
        validate_relation_key(scope_key)
        subjects = frozenset(validate_resource_id(subject) for subject in subject_ids)
        if not subjects:
            return ()
        return tuple(sorted(
            (record for record in self._iter_records()
             if record.scope_key == scope_key and record.kind == kind
             and record.subject_id in subjects),
            key=lambda record: (record.sort_key, record.key),
        ))

    async def list_records(self, query: RecordQuery) -> tuple[StoredRecord, ...]:
        values = [
            record for record in self._iter_records() if _matches_record(record, query)
        ]
        values.sort(key=lambda record: (record.sort_key, record.key))
        if query.after_sort_key is not None and query.after_key is not None:
            values = [
                record
                for record in values
                if (record.sort_key, record.key)
                > (query.after_sort_key, query.after_key)
            ]
        elif query.after_sort_key is not None:
            values = [record for record in values if record.sort_key > query.after_sort_key]
        if query.limit is not None:
            values = values[: query.limit]
        return tuple(values)

    async def scan_records(self) -> tuple[StoredRecord, ...]:
        return tuple(self._iter_records())

    async def scan_records_page(
        self,
        *,
        after: RecordScanCursor | None,
        limit: int,
    ) -> tuple[StoredRecord, ...]:
        _require_scan_limit(limit)
        values = sorted(
            self._iter_records(),
            key=lambda value: (value.kind, value.key),
        )
        if after is not None:
            values = [
                value
                for value in values
                if (value.kind, value.key)
                > (after.kind, after.key)
            ]
        return tuple(values[:limit])


    def _run_counter(self, key: bytes) -> tuple[bytes, int] | None:
        address = None if self.run_counters is None else run_counter_address(key, store_key=self._store_key)
        return None if address is None else (address[0], RUN_COUNTER_COLUMNS.index(address[1]))

    def _run_counter_value(self, owner: bytes, index: int) -> int | None:
        if owner not in self.records:
            return None
        assert self.run_counters is not None
        value = self.run_counters.get(owner, (None, None, None))[index]
        if value is not None and (type(value) is not int or value < 0):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "memory_transaction", "reason": "run_counter_invalid"},
            )
        return value

    def _set_run_counter(self, owner: bytes, index: int, value: int | None) -> None:
        assert self.run_counters is not None
        values = list(self.run_counters.get(owner, (None, None, None)))
        values[index] = value
        self.run_counters[owner] = tuple(values)

    async def get_sequence(self, key: bytes) -> int:
        validate_stream_key(key)
        address = self._run_counter(key)
        if address is not None:
            return self._run_counter_value(*address) or 0
        return self.sequences.get(key, 0)

    async def get_sequences(self, keys: Sequence[bytes]) -> Mapping[bytes, int]:
        return {key: await self.get_sequence(key) for key in keys}

    async def scan_sequences(self) -> Mapping[bytes, int]:
        values = dict(self.sequences)
        if self.run_counters is not None:
            for owner in self.run_counters:
                for index, stream in enumerate(run_counter_streams(owner, store_key=self._store_key)):
                    value = self._run_counter_value(owner, index)
                    if value is not None:
                        values[stream] = value
        return dict(sorted(values.items()))

    async def scan_sequences_page(
        self,
        *,
        after: bytes | None,
        limit: int,
    ) -> Mapping[bytes, int]:
        _require_scan_limit(limit)
        if after is not None:
            validate_stream_key(after)
        return dict([
            (key, value) for key, value in (await self.scan_sequences()).items()
            if after is None or key > after
        ][:limit])

    async def next_sequence(self, key: bytes) -> int:
        return await self.reserve_sequence(key, 1)

    async def reserve_sequence(self, key: bytes, count: int) -> int:
        return (await self.reserve_sequences({key: count}))[key]

    async def reserve_sequences(self, requests: Mapping[bytes, int]) -> Mapping[bytes, int]:
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 1
               for count in requests.values()):
            raise ValueError("sequence reservation count must be a positive integer")
        addresses = {}
        values = {}
        for key in requests:
            validate_stream_key(key)
        try:
            for key in sorted(requests):
                address = self._run_counter(key)
                if address is not None and address[0] not in self.records:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                addresses[key] = address
                values[key] = await self.get_sequence(key) + requests[key]
        except BaseException as error:
            if self.mutation_error is None:
                self.mutation_error = error
            raise
        for key, value in values.items():
            address = addresses[key]
            if address is None:
                self.sequences[key] = value
            else:
                self._set_run_counter(*address, value)
        return values

    async def advance_sequence(self, key: bytes, expected: int) -> int:
        validate_stream_key(key)
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
            raise ValueError("expected sequence must be a non-negative integer")
        address = self._run_counter(key)
        current = self.sequences.get(key, 0) if address is None else self._run_counter_value(*address)
        if current != expected:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        return await self.next_sequence(key)

    async def delete_sequence(self, key: bytes) -> None:
        await self.delete_sequences((key,))

    async def delete_sequences(self, keys: Sequence[bytes]) -> None:
        for key in sorted(set(validate_stream_key(key) for key in keys)):
            address = self._run_counter(key)
            if address is None:
                self.sequences.pop(key, None)
            elif address[0] in self.records:
                self._set_run_counter(*address, None)

    async def insert_fact(self, fact: StoredFact) -> None:
        key = (fact.stream_key, fact.sequence)
        if key in self.facts:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if fact.owner_key not in self.guarded_record_keys:
            raise RuntimeError("fact owner must be guarded in the current transaction")
        self.facts[key] = fact

    async def insert_facts(self, facts: Sequence[StoredFact]) -> None:
        for fact in facts:
            await self.insert_fact(fact)

    async def get_facts(
        self, stream_key: bytes, sequences: Sequence[int],
    ) -> tuple[StoredFact, ...]:
        validate_stream_key(stream_key)
        return tuple(
            fact for sequence in sorted(set(sequences))
            if (fact := self.facts.get((stream_key, sequence))) is not None
        )

    async def list_facts(self, query: FactQuery) -> tuple[StoredFact, ...]:
        if (
            query.limit is not None and query.subject_id is None
            and not query.latest and not query.latest_per_subject
        ):
            start = 1 if query.after_sequence is None else query.after_sequence + 1
            consecutive: list[StoredFact] = []
            for sequence in range(start, start + query.limit):
                fact = self.facts.get((query.stream_key, sequence))
                if fact is None:
                    break
                consecutive.append(fact)
            if len(consecutive) == query.limit:
                return tuple(consecutive)
        values = [
            fact
            for fact in self.facts.values()
            if fact.stream_key == query.stream_key
        ]
        if query.after_sequence is not None:
            values = [fact for fact in values if fact.sequence > query.after_sequence]
        if query.subject_id is not None:
            values = [fact for fact in values if fact.subject_id == query.subject_id]
        values.sort(key=lambda fact: fact.sequence)
        if query.latest:
            return () if not values else (values[-1],)
        if query.latest_per_subject:
            latest: dict[str | None, StoredFact] = {}
            for fact in values:
                latest[fact.subject_id] = fact
            values = sorted(latest.values(), key=lambda fact: fact.sequence)
        if query.limit is not None:
            values = values[: query.limit]
        return tuple(values)

    async def scan_facts(self) -> tuple[StoredFact, ...]:
        return tuple(self.facts.values())

    async def scan_facts_page(
        self,
        *,
        after: FactScanCursor | None,
        limit: int,
    ) -> tuple[StoredFact, ...]:
        _require_scan_limit(limit)
        values = sorted(
            self.facts.values(),
            key=lambda value: (value.stream_key, value.sequence),
        )
        if after is not None:
            values = [
                value
                for value in values
                if (value.stream_key, value.sequence)
                > (after.stream_key, after.sequence)
            ]
        return tuple(values[:limit])

    async def delete_fact_streams(self, owner_key: bytes) -> None:
        for key, fact in tuple(self.facts.items()):
            if fact.owner_key == owner_key:
                del self.facts[key]

    async def insert_operation(self, value: StoredOperation) -> None:
        if value.key in self.operations:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if self._operation_key(value.stream_key, value.sequence) is not None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self.operations[value.key] = value
        self._set_operation_key(value.stream_key, value.sequence, value.key)

    async def get_operation(self, key: bytes) -> StoredOperation | None:
        return self.operations.get(key)

    async def get_operations(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredOperation]:
        return {key: value for key in dict.fromkeys(keys)
                if (value := self.operations.get(key)) is not None}

    async def replace_operation(
        self,
        value: StoredOperation,
        *,
        expected_state: str,
    ) -> bool:
        current = self.operations.get(value.key)
        if current is None or current.state != expected_state:
            return False
        validate_operation_replacement(current, value)
        self.operations[value.key] = value
        return True

    async def list_operations(self, query: OperationQuery) -> tuple[StoredOperation, ...]:
        values = [
            operation
            for operation in self.operations.values()
            if (
                query.stream_key is None
                or operation.stream_key == query.stream_key
            )
            and (query.states is None or operation.state in query.states)
            and (query.after_sequence is None or operation.sequence > query.after_sequence)
            and (
                query.through_sequence is None
                or operation.sequence <= query.through_sequence
            )
            and (
                query.compactable is None
                or operation.compactable == query.compactable
            )
        ]
        values.sort(key=lambda operation: (operation.sequence, operation.key))
        if query.limit is not None:
            values = values[: query.limit]
        return tuple(values)

    async def scan_operations(self) -> tuple[StoredOperation, ...]:
        return tuple(self.operations.values())

    async def scan_operations_page(
        self,
        *,
        after: OperationScanCursor | None,
        limit: int,
    ) -> tuple[StoredOperation, ...]:
        _require_scan_limit(limit)
        values = sorted(
            self.operations.values(),
            key=lambda value: value.key,
        )
        if after is not None:
            values = [
                value for value in values if value.key > after.key
            ]
        return tuple(values[:limit])

    async def delete_operations(
        self,
        query: OperationQuery,
    ) -> tuple[StoredOperation, ...]:
        values = await self.list_operations(query)
        for value in values:
            del self.operations[value.key]
            self._set_operation_key(value.stream_key, value.sequence, None)
        return values

    def _operation_key(self, stream: bytes, sequence: int) -> bytes | None:
        changes = self.operation_stream_changes.get(stream)
        if changes is not None and sequence in changes:
            return changes[sequence]
        return self._operation_streams.get(stream, {}).get(sequence)

    def _set_operation_key(
        self,
        stream: bytes,
        sequence: int,
        key: bytes | None,
    ) -> None:
        self.operation_stream_changes.setdefault(stream, {})[sequence] = key


def _matches_record(record: StoredRecord, query: RecordQuery) -> bool:
    if query.scope_key is not None and record.scope_key != query.scope_key:
        return False
    if query.parent_key is not None and record.parent_key != query.parent_key:
        return False
    if query.kind is not None and record.kind != query.kind:
        return False
    if query.sort_key_prefix is not None and not record.sort_key.startswith(
        query.sort_key_prefix
    ):
        return False
    from ._record_query import ExecutionRecoveryCandidateQuery, record_scan_projection
    if isinstance(query, ExecutionRecoveryCandidateQuery):
        return record_scan_projection(record.kind, record.state, record.data) == "e:1"
    return query.states is None or record.state in query.states


def _require_scan_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("scan page limit must be positive")


async def _validate_transaction_integrity(
    transaction: StateTransaction,
) -> None:
    records = {
        record.key
        for record in await transaction.scan_records()
    }
    facts = await transaction.scan_facts()
    for fact in facts:
        if fact.owner_key not in records:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "memory_transaction", "reason": "fact_owner_missing"},
            )
    fact_sequences: dict[bytes, list[int]] = {}
    for fact in facts:
        fact_sequences.setdefault(fact.stream_key, []).append(fact.sequence)
    for sequences in fact_sequences.values():
        if sorted(sequences) != list(range(1, max(sequences) + 1)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "memory_transaction", "reason": "fact_sequence_gap"},
            )


__all__ = ["_MemoryTransaction", "_validate_transaction_integrity"]

