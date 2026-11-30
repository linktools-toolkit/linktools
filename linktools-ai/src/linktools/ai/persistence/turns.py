#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Source-owned live turn admissions, independent of disposable display content."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Protocol, TypeVar, runtime_checkable
from uuid import uuid4

from ..core import JsonValue, canonical_json_bytes, validate_persistence_namespace, validate_tenant_id, validate_resource_id
from ..errors import AIError, ErrorCode
from ..storage import Lease, TurnCoordination, TurnScope, TurnScopeIdentity, RenewingTurnScope, sql_observation_phase, sql_observation_scope
from ._execution_authority import ExecutionAuthority, SourceTurnRevoked
from ._sql import SqlStateStore
from ._ordinary_lineage import SessionTurnSegment, decode_session_lineage
from ._session_turn_sql import (
    MAX_REMEMBERED_SCOPE_BYTES, MAX_REMEMBERED_SCOPES, CanonicalDeferredFrontier, SessionInstructionFrontier,
    SessionTurnKey, SqlSessionTurnReader, SqlSessionTurns, decode_instruction_scopes,
)
from ._split_step_source import SplitStepPin, SplitStepSourceObservation, SplitStepWaiting, SqlSplitStepSource
from ._turn_sql import STANDALONE, SqlTurnNotOwned, turn_hex, turn_session_address
from ._turn_sql_schema import TURN_REQUEST_MAX_BYTES
from .state import (
    RecordLeaseTransition, RecordReplacement, StateGroupTransaction, StateStore, StateTransaction, StateTransactionNestingError,
    StoredRecord, active_state_scope, record_key, scope_key, state_store_key,
)

if TYPE_CHECKING:
    from datetime import datetime

    from .contracts import IdempotencyRecord, IdempotencyRepository
    from ._execution_authority import InitialExecutionAuthority


_Value = TypeVar("_Value")
_KINDS = frozenset({"turn_session", "turn_request", "turn_execution"})
_FIELDS = {
    "turn_session": {"format", "scope", "session_key", "execution_id", "request_key"},
    "turn_request": {"format", "scope", "session_key", "request_key", "request_digest", "execution_id"},
    "turn_execution": {"format", "scope", "session_key", "request_key", "request_digest", "execution_id",
                       "owner_id", "token", "fence", "cancel_requested", "receipt_id", "receipt_kind"},
}
_IDENTITIES = {"turn_session": "session_key", "turn_request": "request_key", "turn_execution": "execution_id"}


def _integrity(reason: str) -> AIError:
    return AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details={"phase": "turn_lease", "reason": reason})


def _text(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("turn identities must be nonempty strings")
    return value


def _duration(seconds: float) -> float:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("turn lease must be finite and positive")
    if seconds > (2 ** 52) / 1000:
        raise ValueError("turn lease exceeds timestamp precision")
    rounded = math.ceil(seconds * 1000) / 1000
    try:
        timedelta(seconds=rounded)
    except OverflowError as error:
        raise ValueError("turn lease duration is not representable") from error
    return rounded


class _TurnRecords:
    def __init__(self, namespace: str, tenant_id: str) -> None:
        self.namespace = validate_persistence_namespace(namespace)
        self.tenant_id = validate_tenant_id(tenant_id)

    def key(self, scope: str, kind: str, identity: str) -> bytes:
        TurnScopeIdentity.validate_scope(scope)
        maximum = 265 if kind == "turn_session" else 257 if kind == "turn_request" else 128
        if not isinstance(identity, str) or not identity or len(identity.encode("utf-8")) > maximum:
            raise ValueError("turn record identity exceeds its owner byte limit")
        return record_key(self.namespace, self.tenant_id, "execution", kind, (scope, identity))

    def make(self, kind: str, data: Mapping[str, JsonValue], *, state: str) -> StoredRecord:
        scope, identity = TurnScopeIdentity.validate_scope(data["scope"]), _text(data[_IDENTITIES[kind]])
        key = self.key(scope, kind, identity)
        return StoredRecord(
            key,
            scope_key(self.namespace, self.tenant_id, "execution", "turn", "scope", (scope,)),
            None, kind, key, state, 0, None, 0, None, dict(data),
        )

    def validate(self, record: StoredRecord) -> StoredRecord:
        try:
            data = record.data
            if record.kind not in _KINDS or set(data) != _FIELDS[record.kind] or type(data["format"]) is not int or data["format"] != 1:
                raise _integrity("lease_record_kind_fields_or_format_mismatch")
            for key in _FIELDS[record.kind] - {"format", "fence", "cancel_requested"}:
                if record.kind == "turn_session" and key in {"execution_id", "request_key"} and data[key] is None:
                    continue
                _text(data[key])
            expected = self.make(record.kind, data, state=record.state)
            if (record.key != expected.key or record.scope_key != expected.scope_key
                    or record.parent_key is not None or record.sort_key != expected.sort_key):
                raise _integrity("lease_record_key_scope_or_sort_order_mismatch")
            if record.kind == "turn_session":
                if record.state == "IDLE":
                    if (data["execution_id"] is not None or data["request_key"] is not None
                            or record.lease_owner is not None or record.lease_expires_at is not None):
                        raise _integrity("idle_session_has_execution_request_or_live_lease")
                elif (record.state != "ACTIVE" or data["execution_id"] is None or data["request_key"] is None
                      or not record.lease_owner or record.lease_fence < 1 or record.lease_expires_at is None):
                    raise _integrity("active_session_missing_execution_request_or_live_lease")
            else:
                if record.state not in {"ACTIVE", "RETIRED"} or (
                    record.lease_owner is not None or record.lease_fence != 0 or record.lease_expires_at is not None
                ):
                    raise _integrity("non_session_record_has_lease_metadata")
            if record.kind == "turn_execution":
                if (isinstance(data["fence"], bool) or not isinstance(data["fence"], int) or data["fence"] < 1
                        or not isinstance(data["cancel_requested"], bool)
                        or data["receipt_kind"] not in {"claim", "renew", "cancel", "release", "expire"}):
                    raise _integrity("execution_receipt_fence_cancel_flag_or_kind_invalid")
                receipt_kind = data["receipt_kind"]
                if (record.state == "ACTIVE" and receipt_kind not in {"claim", "renew", "cancel"}
                        or record.state == "RETIRED" and receipt_kind not in {"release", "expire"}
                        or receipt_kind == "cancel" and not data["cancel_requested"]
                        or receipt_kind == "claim" and (data["receipt_id"] != data["token"] or data["cancel_requested"])):
                    raise _integrity("execution_receipt_state_inconsistent_with_kind")
        except (KeyError, TypeError, ValueError) as error:
            raise _integrity("lease_record_fields_invalid") from error
        return record

    def graph(self, execution: StoredRecord, request: StoredRecord, session: StoredRecord) -> _Graph:
        for record in (execution, request, session):
            self.validate(record)
        e, r, s = execution.data, request.data, session.data
        if (execution.state != "ACTIVE" or request.state != "ACTIVE" or session.state != "ACTIVE"
                or any(e[key] != r[key] for key in ("scope", "session_key", "request_key", "request_digest", "execution_id"))
                or any(e[key] != s[key] for key in ("scope", "session_key", "request_key", "execution_id"))
                or session.lease_owner != e["token"] or session.lease_fence != e["fence"]):
            raise _integrity("lease_records_disagree_on_execution_request_scope_or_owner")
        return _Graph(execution, request, session)


@dataclass(frozen=True, slots=True)
class _Graph:
    execution: StoredRecord
    request: StoredRecord
    session: StoredRecord

    def signature(self) -> bytes:
        return canonical_json_bytes([
            [record.kind, record.state, dict(record.data), record.lease_owner, record.lease_fence,
             None if record.lease_expires_at is None else record.lease_expires_at.isoformat()]
            for record in (self.execution, self.request, self.session)
        ])


@runtime_checkable
class _ClockedRecordReader(Protocol):
    """Read the first snapshot row and current source time as one statement."""

    def supports_clocked_records(self) -> bool: ...

    async def observe_record(self, store: StateStore, key: bytes) -> tuple[StoredRecord, datetime] | None: ...


class _TurnGraphReadError(AIError):
    def __init__(self, anchor: StoredRecord) -> None:
        super().__init__(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "turn_lease_read", "reason": "turn_lease_graph_not_available_for_anchor"},
        )
        self.anchor = anchor


@dataclass(frozen=True, slots=True)
class SourceTurnWriteFence:
    store: SqlStateStore
    authority: "ExecutionAuthority"

    async def guard(self, execution_id: str) -> None:
        if execution_id != self.authority.execution_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        await self.store._turn_transaction().require_execution_authority(self.authority)

    async def guard_execution_revision(
        self, target: StateStore, transaction: StateTransaction, execution_id: str, key: bytes, revision: int,
    ) -> int | None:
        if target is not self.store or execution_id != self.authority.execution_id or key != self.authority.key:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        return await self.store._turn_transaction().require_execution_authority(self.authority, revision=revision)


class StateTurnCoordination:
    """Atomic S/R/E admissions over one borrowed, initialized StateStore.

    Session anchors and the latest execution receipt are retained. A logical
    execution may be reclaimed after its old owner expires or releases; owner
    IDs must be fresh. Fences advance per session; only the complete
    opaque lease key, token and fence identify an owner. Authority reads use the
    source, never a display cache.
    Lease durations round upward to milliseconds. Stored authority must only be
    restored as a complete offline resource, never rolled back beneath a live
    producer or cloned into concurrent writers. This object supplies turn
    authority and its ownership lifetime independently of display caches.
    Bind it after Persistence is ready and before opening any Runtime.
    """

    def __init__(
        self, store: StateStore, *, namespace: str, tenant_id: str,
        read_only: bool = False, require_ready: Callable[[], None] | None = None,
        _coowned: bool = False, _runtime_sql: bool = False,
    ) -> None:
        from ._turn_sql_schema import RUNTIME_TURN_SCOPE

        self._read_only = read_only
        self._require_ready = require_ready
        self._store = store
        self._runtime_sql = ((_runtime_sql or _coowned) and type(store) is SqlStateStore and
                             store.store_key == state_store_key(namespace, tenant_id, "execution"))
        if _coowned and not self._runtime_sql:
            raise ValueError("coowned Runtime receipts require the SQL Execution partition")
        self._execution_row_authority = _coowned
        self._native_execution_receipts = _coowned
        self._split_execution_receipts = self._runtime_sql and not _coowned
        if self._runtime_sql:
            store.bind_runtime_turn_scope(TurnScopeIdentity(namespace, tenant_id, RUNTIME_TURN_SCOPE))
        self._records = _TurnRecords(namespace, tenant_id)

    @property
    def _coowned(self) -> bool:
        return self._execution_row_authority

    def _sql_source(self, scope: str) -> SqlStateStore | None:
        from ._turn_sql_schema import RUNTIME_TURN_SCOPE
        return self._store if self._runtime_sql and scope == RUNTIME_TURN_SCOPE else None

    async def _capture_sql_turn(self, source, scope, *, route, identity):
        if route == "session":
            kind, key = turn_session_address(identity)
            if kind == STANDALONE:
                route, identity = "request", key.decode("ascii")

        async def capture(_tx):
            result = await source._turn_transaction()._read_native_execution_receipt(
                scope, route=route, identity=identity, split=self._split_execution_receipts,
            )
            return None if result is None else result[2]

        return await source.read(capture)

    async def _observe_sql_turn(self, source, scope, *, route, identity):
        observation = await self._capture_sql_turn(source, scope, route=route, identity=identity)
        return None if observation is None or observation.expired else observation.proof

    def _local_scope(self, scope: TurnScopeIdentity) -> str:
        if not isinstance(scope, TurnScopeIdentity):
            raise TypeError("turn scope must be a TurnScopeIdentity")
        if (scope.namespace, scope.tenant_id) != (self._records.namespace, self._records.tenant_id):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if self._coowned and self._sql_source(scope.scope) is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        return scope.scope

    def enter(
        self, scope: TurnScopeIdentity, *, session_key: str, request_key: str,
        request_digest: str, execution_id: str, owner_id: str,
    ) -> TurnScope:
        self._local_scope(scope)
        return RenewingTurnScope(
            self, scope, session_key=session_key, request_key=request_key,
            request_digest=request_digest, execution_id=execution_id, owner_id=owner_id,
        )

    def _enter_existing(
        self, scope: TurnScopeIdentity, *, session_key: str, request_key: str,
        request_digest: str, execution_id: str, owner_id: str,
    ) -> TurnScope:
        local_scope = self._local_scope(scope)
        source = self._sql_source(local_scope)
        if source is None:
            return self.enter(scope, session_key=session_key, request_key=request_key,
                              request_digest=request_digest, execution_id=execution_id, owner_id=owner_id)
        kind, _ = turn_session_address(session_key)
        if kind != STANDALONE and not self._split_execution_receipts:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        async def claim(seconds: float) -> TurnCoordination | None:
            token = uuid4().hex

            async def regrant(_tx: StateTransaction) -> TurnCoordination | None:
                try:
                    transaction = source._turn_transaction()
                    if self._split_execution_receipts and kind != STANDALONE:
                        from ._split_turn_anchor import SplitSessionTurnTransactions
                        return await SplitSessionTurnTransactions(transaction, scope).regrant(
                            session_key=session_key, request_key=request_key, request_digest=request_digest,
                            execution_id=execution_id, owner_id=owner_id, token=token, duration=_duration(seconds),
                        )
                    return await transaction._regrant_native_execution_receipt(
                        scope, session_key=session_key,
                        execution_id=execution_id, request_key=request_key, request_digest=request_digest,
                        owner_id=owner_id, token=token, duration=_duration(seconds),
                        split=self._split_execution_receipts,
                    )
                except SqlTurnNotOwned as error:
                    raise AIError(ErrorCode.STORAGE_CONFLICT) from error

            return await self._mutation(regrant, lambda: self._confirmed(
                local_scope, execution_id, receipt=token, kind="claim",
                expected_claim=(session_key, request_key, request_digest, owner_id),
            ))

        return RenewingTurnScope(
            self, scope, session_key=session_key, request_key=request_key,
            request_digest=request_digest, execution_id=execution_id, owner_id=owner_id, _claim=claim,
        )

    def _outside_transaction(self) -> None:
        if self._require_ready is not None:
            self._require_ready()
        if active_state_scope() is not None:
            raise StateTransactionNestingError("turn authority requires independent source transaction scopes")

    def _writable(self) -> None:
        self._outside_transaction()
        if self._read_only:
            raise StateTransactionNestingError("read-only turn authority cannot mutate admissions")

    async def _load(self, tx: StateTransaction, scope: str, kind: str, identity: str) -> StoredRecord | None:
        record = await tx.get_record(self._records.key(scope, kind, identity))
        return None if record is None else self._records.validate(record)

    async def _graph(
        self, tx: StateTransaction, anchor: StoredRecord, *,
        prefetched: Mapping[bytes, StoredRecord] | None = None,
    ) -> _Graph:
        scope = _text(anchor.data["scope"])
        identities = {"turn_execution": _text(anchor.data["execution_id"]),
                      "turn_request": _text(anchor.data["request_key"]),
                      "turn_session": _text(anchor.data["session_key"])}
        keys = {kind: self._records.key(scope, kind, identity)
                for kind, identity in identities.items() if kind != anchor.kind}
        try:
            found = await tx.get_records(tuple(keys.values())) if prefetched is None else prefetched
            records = {anchor.kind: anchor}
            for kind, key in keys.items():
                record = found.get(key)
                if record is None:
                    raise _integrity("claimed_lease_record_set_incomplete")
                records[kind] = self._records.validate(record)
            return self._records.graph(records["turn_execution"], records["turn_request"], records["turn_session"])
        except AIError as error:
            if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                raise _TurnGraphReadError(anchor) from error
            raise

    async def _anchor(self, tx: StateTransaction, scope: str, kind: str, identity: str) -> _Graph | None:
        return await self._resolve_anchor(tx, scope, kind, await self._load(tx, scope, kind, identity))

    async def _resolve_anchor(
        self, tx: StateTransaction, scope: str, kind: str, anchor: StoredRecord | None,
    ) -> _Graph | None:
        if anchor is None or anchor.state == "IDLE":
            return None
        if anchor.state == "RETIRED":
            execution = (anchor if kind == "turn_execution" else
                         await self._load(tx, scope, "turn_execution", _text(anchor.data["execution_id"])))
            if execution is None or execution.state != "RETIRED" or any(
                anchor.data[key] != execution.data[key]
                for key in ({"scope", "execution_id"} if kind == "turn_execution"
                            else {"scope", "execution_id", "session_key", "request_key", "request_digest"})
            ):
                raise _TurnGraphReadError(anchor)
            return None
        return await self._graph(tx, anchor)

    async def _anchor_advanced(self, error: _TurnGraphReadError) -> bool:
        # A fresh source scope must bypass the failed callback's record cache.
        current = await self._store.read(lambda tx: tx.get_record(error.anchor.key))
        if current is None:
            return False
        self._records.validate(current)
        return current.storage_revision > error.anchor.storage_revision

    async def _observe(self, scope: str, kind: str, identity: str) -> _Graph | None:
        self._outside_transaction()
        _text(scope)
        _text(identity)

        async def anchor_observation(tx: StateTransaction) -> tuple[_Graph | None, datetime | None]:
            active = active_state_scope()
            reader = None if active is None else active.record_reader
            if not isinstance(reader, _ClockedRecordReader) or not reader.supports_clocked_records():
                return await self._anchor(tx, scope, kind, identity), None
            observation = await reader.observe_record(self._store, self._records.key(scope, kind, identity))
            if observation is None:
                return None, None
            anchor, sampled = observation
            return await self._resolve_anchor(tx, scope, kind, self._records.validate(anchor)), sampled

        for attempt in range(3):
            try:
                first, sampled = await self._store.read(anchor_observation)
                if first is None:
                    return None
                if sampled is not None:
                    return None if first.session.lease_expires_at <= sampled else first
                # Backends without a coupled clock retain the bracketed read.
                sampled = await self._store.read(lambda tx: tx.now())
                second = await self._store.read(lambda tx: self._anchor(tx, scope, kind, identity))
                if second is None:
                    return None
                if first.signature() == second.signature():
                    return None if second.session.lease_expires_at <= sampled else second
            except _TurnGraphReadError as error:
                if not await self._anchor_advanced(error):
                    raise
            if attempt < 2:
                await asyncio.sleep(0)
        raise AIError(ErrorCode.STORAGE_CONFLICT)

    def _coordination(self, graph: _Graph, *, owned: bool = False) -> TurnCoordination:
        data = graph.execution.data
        lease = None
        if owned:
            lease = Lease(canonical_json_bytes([
                "state-turn", 1, self._records.namespace, self._records.tenant_id,
                data["scope"], data["execution_id"], data["session_key"], data["request_key"],
            ]).decode("utf-8"), data["fence"], data["token"])
        return TurnCoordination(data["execution_id"], data["owner_id"], data["cancel_requested"], lease)

    async def read_turn(self, scope: TurnScopeIdentity, execution_id: str) -> TurnCoordination | None:
        local_scope = self._local_scope(scope)
        if (source := self._sql_source(local_scope)) is not None:
            self._outside_transaction()
            proof = await self._observe_sql_turn(source, scope, route="execution", identity=execution_id)
            return None if proof is None else proof.coordination(scope)
        graph = await self._observe(self._local_scope(scope), "turn_execution", execution_id)
        return None if graph is None else self._coordination(graph)

    async def read_turn_by_request(self, scope: TurnScopeIdentity, request_key: str) -> TurnCoordination | None:
        local_scope = self._local_scope(scope)
        if (source := self._sql_source(local_scope)) is not None:
            self._outside_transaction()
            proof = await self._observe_sql_turn(source, scope, route="request", identity=request_key)
            return None if proof is None else proof.coordination(scope)
        graph = await self._observe(self._local_scope(scope), "turn_request", request_key)
        return None if graph is None else self._coordination(graph)

    async def read_admission_request(
        self, requests: IdempotencyRepository, scope: TurnScopeIdentity, *,
        idempotency_scope: str, idempotency_key: str, request_key: str,
    ) -> tuple[IdempotencyRecord | None, TurnCoordination | None]:
        """Read the durable receipt and, only on a miss, the source turn graph."""
        self._outside_transaction()
        local_scope = self._local_scope(scope)
        request_key = _text(request_key)
        group = self._store.storage_group
        if requests.state_store.storage_group is not group:
            raise StateTransactionNestingError("admission receipt and authority must share a state group")

        if (source := self._sql_source(local_scope)) is not None:
            async def sql_capture(transaction: StateGroupTransaction):
                receipt = await requests.get(idempotency_scope, idempotency_key, tenant_id=scope.tenant_id)
                return receipt, None if receipt is not None else await self._capture_sql_turn(
                    source, scope, route="request", identity=request_key,
                )

            stores = tuple(dict.fromkeys((self._store, requests.state_store)))
            receipt, observed = await group.read_many(stores, sql_capture)
            if observed is not None and observed.expired:
                previous = observed
                with sql_observation_scope("coordination.admission.recheck_expiry"):
                    receipt, observed = await group.read_many(stores, sql_capture)
                if observed is not None and observed.expired and (
                    (observed.proof.session_key, observed.slot_revision) !=
                    (previous.proof.session_key, previous.slot_revision)
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            return receipt, None if observed is None or observed.expired else observed.proof.coordination(scope)

        async def capture(
            transaction: StateGroupTransaction,
        ) -> tuple[IdempotencyRecord | None, _Graph | None, bool]:
            receipt = await requests.get(idempotency_scope, idempotency_key, tenant_id=scope.tenant_id)
            if receipt is not None:
                return receipt, None, False
            turn = transaction.transaction(self._store)
            graph = await self._anchor(turn, local_scope, "turn_request", request_key)
            return None, graph, graph is not None and graph.session.lease_expires_at <= await turn.now()

        stores = tuple(dict.fromkeys((self._store, requests.state_store)))
        receipt, graph, expired = await group.read_many(stores, capture)
        if graph is not None and expired:
            # The receipt fixed the snapshot before the lazy clock sample. A
            # pre-expiry renewal may already have committed outside that view.
            previous = graph
            with sql_observation_scope("coordination.admission.recheck_expiry"):
                receipt, graph, expired = await group.read_many(stores, capture)
            if graph is not None and expired and (
                graph.session.key != previous.session.key
                or graph.session.storage_revision != previous.session.storage_revision
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        return receipt, None if graph is None or expired else self._coordination(graph)

    async def read_turn_by_session(self, scope: TurnScopeIdentity, session_key: str) -> TurnCoordination | None:
        local_scope = self._local_scope(scope)
        if (source := self._sql_source(local_scope)) is not None:
            self._outside_transaction()
            proof = await self._observe_sql_turn(source, scope, route="session", identity=session_key)
            return None if proof is None else proof.coordination(scope)
        graph = await self._observe(self._local_scope(scope), "turn_session", session_key)
        return None if graph is None else self._coordination(graph)

    @sql_observation_phase("coordination.session.verify_cached_fence")
    async def matches_session_generation(
        self, scope: TurnScopeIdentity, session_key: str, execution_id: str, owner_id: str, fence: int,
    ) -> bool:
        """Validate a display hint without exposing its owner's lease."""
        local_scope = self._local_scope(scope)
        if (source := self._sql_source(local_scope)) is not None:
            self._outside_transaction()
            proof = await self._observe_sql_turn(source, scope, route="session", identity=session_key)
            return proof is not None and (proof.execution_id, proof.owner_id, proof.fence) == (execution_id, owner_id, fence)
        graph = await self._observe(self._local_scope(scope), "turn_session", session_key)
        if graph is None:
            return False
        data = graph.execution.data
        return data["execution_id"] == execution_id and data["owner_id"] == owner_id and data["fence"] == fence

    async def _replace(self, tx: StateTransaction, record: StoredRecord, **changes: object) -> StoredRecord:
        candidate = replace(record, storage_revision=record.storage_revision + 1, **changes)
        if not await tx.replace_record(candidate, expected_storage_revision=record.storage_revision):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        return candidate

    async def _retire(self, tx: StateTransaction, graph: _Graph, *, receipt: str, kind: str) -> StoredRecord:
        execution = replace(graph.execution, storage_revision=graph.execution.storage_revision + 1,
                            state="RETIRED", data={**graph.execution.data, "receipt_id": receipt, "receipt_kind": kind})
        request = replace(graph.request, storage_revision=graph.request.storage_revision + 1, state="RETIRED")
        session = replace(graph.session, storage_revision=graph.session.storage_revision + 1,
                          state="IDLE", lease_owner=None, lease_expires_at=None,
                          data={**graph.session.data, "execution_id": None, "request_key": None})
        for record in (execution, request, session):
            self._records.validate(record)
        await tx.replace_records(tuple(
            RecordReplacement(record, original.storage_revision)
            for record, original in zip((execution, request, session), (graph.execution, graph.request, graph.session))
        ))
        return session

    async def _mutation(
        self, callback: Callable[[StateTransaction], Awaitable[_Value]],
        readback: Callable[[], Awaitable[_Value | None]], *, session_store: SqlStateStore | None = None,
    ) -> _Value:
        self._writable()

        async def mutate(group: StateGroupTransaction) -> _Value:
            return await callback(group.transaction(self._store))

        for attempt in range(3):
            try:
                if session_store is not None:
                    return await self._store.storage_group.mutate((self._store, session_store), mutate)
                return await self._store.mutate(callback)
            except _TurnGraphReadError as error:
                # The failed mutation has rolled back before rechecking authority.
                if not await self._anchor_advanced(error):
                    raise
                if attempt == 2:
                    raise AIError(ErrorCode.STORAGE_CONFLICT) from error
                await asyncio.sleep(0)
            except SqlTurnNotOwned:
                raise
            except AIError as error:
                if error.code is ErrorCode.STORAGE_CONFLICT and attempt < 2:
                    await asyncio.sleep(0)
                    continue
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    try:
                        confirmed = await readback()
                    except Exception as read_error:
                        raise error from read_error
                    if confirmed is not None:
                        return confirmed
                raise
        raise AssertionError("unreachable mutation attempt")

    async def _confirmed(
        self, scope: str, execution_id: str, *, receipt: str, kind: str,
        expected_claim: tuple[str, str, str, str] | None = None,
    ) -> TurnCoordination | bool | None:
        if (source := self._sql_source(scope)) is not None:
            full_scope = TurnScopeIdentity(self._records.namespace, self._records.tenant_id, scope)
            return await source.read(lambda _tx: source._turn_transaction()._confirm_native_execution_receipt(
                full_scope, execution_id=execution_id, receipt=receipt, kind=kind, expected_claim=expected_claim,
                split=self._split_execution_receipts,
            ))
        execution = await self._store.read(lambda tx: self._load(tx, scope, "turn_execution", execution_id))
        if execution is None:
            return None
        if kind == "release":
            return (True if execution.state == "RETIRED" and execution.data["receipt_id"] == receipt
                    and execution.data["receipt_kind"] == kind else None)
        graph = await self._observe(scope, "turn_execution", execution_id)
        if graph is None:
            return None
        data = graph.execution.data
        if kind == "claim":
            if data["token"] != receipt:
                return None
        elif data["receipt_id"] != receipt or data["receipt_kind"] != kind:
            return None
        if kind == "cancel":
            return True if data["cancel_requested"] else None
        return self._coordination(graph, owned=True)

    async def claim_turn(
        self, scope: TurnScopeIdentity, *, session_key: str, request_key: str, request_digest: str,
        execution_id: str, owner_id: str, lease_seconds: float,
    ) -> TurnCoordination | None:
        local_scope = self._local_scope(scope)
        for value in (session_key, request_key, request_digest, execution_id, owner_id):
            _text(value)
        if self._sql_source(local_scope) is not None:
            validate_resource_id(execution_id)
            try:
                turn_session_address(session_key)
                turn_hex(request_key, TURN_REQUEST_MAX_BYTES)
                turn_hex(request_digest, 64)
                turn_hex(owner_id, 32)
            except (UnicodeError, ValueError) as error:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
        duration = _duration(lease_seconds)
        token = uuid4().hex

        async def claim(tx: StateTransaction) -> TurnCoordination | None:
            return await self._claim_in_transaction(
                tx, local_scope, session_key=session_key, request_key=request_key,
                request_digest=request_digest, execution_id=execution_id,
                owner_id=owner_id, duration=duration, token=token,
            )

        return await self._mutation(claim, lambda: self._confirmed(
            local_scope, execution_id, receipt=token, kind="claim",
            expected_claim=(session_key, request_key, request_digest, owner_id),
        ))

    async def _claim_in_transaction(
        self, tx: StateTransaction, local_scope: str, *,
        session_key: str, request_key: str, request_digest: str,
        execution_id: str, owner_id: str, duration: float, token: str,
        publish: "Callable[[InitialExecutionAuthority], Awaitable[int]] | None" = None,
    ) -> TurnCoordination | None:
        if (source := self._sql_source(local_scope)) is not None:
            scope = TurnScopeIdentity(self._records.namespace, self._records.tenant_id, local_scope)
            kind, address = turn_session_address(session_key)
            if kind != STANDALONE:
                if self._split_execution_receipts:
                    from ._split_turn_anchor import SplitSessionTurnTransactions
                    if publish is not None:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    return await SplitSessionTurnTransactions(source._turn_transaction(), scope).claim(
                        session_key=session_key, request_key=request_key, request_digest=request_digest,
                        execution_id=execution_id, owner_id=owner_id, token=token, duration=duration,
                    )
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            if address != turn_hex(request_key, TURN_REQUEST_MAX_BYTES):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            return await source._turn_transaction()._claim_execution_owned_standalone(
                scope, execution_id=execution_id, request_key=request_key, request_digest=request_digest,
                duration=duration, owner_id=owner_id, token=token, publish=publish,
            )
        keys = {"turn_session": self._records.key(local_scope, "turn_session", session_key),
                "turn_request": self._records.key(local_scope, "turn_request", request_key),
                "turn_execution": self._records.key(local_scope, "turn_execution", execution_id)}
        found = await tx.get_records(tuple(keys.values()))
        records = {kind: None if found.get(key) is None else self._records.validate(found[key])
                   for kind, key in keys.items()}
        session, request, proposed = (records[kind] for kind in ("turn_session", "turn_request", "turn_execution"))
        if session is None and request is None and proposed is None:
            common: dict[str, JsonValue] = {
                "format": 1, "scope": local_scope, "session_key": session_key, "request_key": request_key,
                "request_digest": request_digest, "execution_id": execution_id,
            }
            session = self._records.make("turn_session", {
                "format": 1, "scope": local_scope, "session_key": session_key,
                "execution_id": execution_id, "request_key": request_key,
            }, state="ACTIVE")
            execution = self._records.make("turn_execution", {
                **common, "owner_id": owner_id, "token": token, "fence": 1,
                "cancel_requested": False, "receipt_id": token, "receipt_kind": "claim",
            }, state="ACTIVE")
            request = self._records.make("turn_request", common, state="ACTIVE")
            # The complete graph and acquired lease become visible in one commit.
            await tx.insert_records((session, execution, request))
            acquired = await tx.transition_record_lease(
                session.key, expected_storage_revision=session.storage_revision,
                transition=RecordLeaseTransition("acquire", token, session.lease_fence, duration),
            )
            if acquired is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            return self._coordination(self._records.graph(execution, request, acquired), owned=True)
        graphs: dict[bytes, _Graph] = {}
        for kind, anchor in (("turn_session", session), ("turn_request", request)):
            if anchor is not None and anchor.state == "ACTIVE":
                graph = await self._anchor(tx, local_scope, kind, _text(anchor.data[_IDENTITIES[kind]]))
                if graph is None:
                    raise _TurnGraphReadError(anchor)
                graphs[graph.session.key] = graph
            elif kind == "turn_request" and anchor is not None:
                await self._anchor(tx, local_scope, kind, request_key)
        protected: dict[bytes, tuple[StoredRecord, bool]] = {}
        sessions = {key: graph.session for key, graph in graphs.items()}
        if session is not None:
            sessions[session.key] = session
        for key, current in sorted(sessions.items()):
            live = (current.lease_owner is not None and current.lease_expires_at is not None
                    and current.lease_expires_at > await tx.now())
            guarded = await tx.transition_record_lease(
                key, expected_storage_revision=current.storage_revision,
                transition=RecordLeaseTransition("guard" if live else "guard_available",
                                                 current.lease_owner, current.lease_fence),
            )
            if guarded is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            protected[key] = guarded, live
        if request is not None and request.state == "ACTIVE":
            graph = graphs[self._records.key(local_scope, "turn_session", _text(request.data["session_key"]))]
            guarded, live = protected[graph.session.key]
            if live:
                if request.data["session_key"] != session_key or request.data["request_digest"] != request_digest:
                    raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                return self._coordination(replace(graph, session=guarded))
        if session is not None and protected[session.key][1]:
            return None
        if proposed is not None:
            if (proposed.data["session_key"] != session_key
                    or proposed.data["request_key"] != request_key
                    or proposed.data["request_digest"] != request_digest
                    or proposed.data["owner_id"] == owner_id):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        for key, graph in sorted(graphs.items()):
            guarded, live = protected[key]
            if live:
                raise _integrity("session_lease_still_live_during_expiration")
            retired = await self._retire(tx, replace(graph, session=guarded), receipt=token, kind="expire")
            if key == self._records.key(local_scope, "turn_session", session_key):
                session = retired
        if session is None:
            session = self._records.make("turn_session", {
                "format": 1, "scope": local_scope, "session_key": session_key,
                "execution_id": None, "request_key": None,
            }, state="IDLE")
            await tx.insert_record(session)
        elif session.key not in graphs:
            session = protected[session.key][0]
        acquired = await tx.transition_record_lease(
            session.key, expected_storage_revision=session.storage_revision,
            transition=RecordLeaseTransition("acquire", token, session.lease_fence, duration),
        )
        if acquired is None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        common: dict[str, JsonValue] = {
            "format": 1, "scope": local_scope, "session_key": session_key, "request_key": request_key,
            "request_digest": request_digest, "execution_id": execution_id,
        }
        execution = self._records.make("turn_execution", {
            **common, "owner_id": owner_id, "token": token, "fence": acquired.lease_fence,
            "cancel_requested": False, "receipt_id": token, "receipt_kind": "claim",
        }, state="ACTIVE")
        previous_execution = await self._load(tx, local_scope, "turn_execution", execution_id) if proposed is not None else None
        if previous_execution is None:
            await tx.insert_record(execution)
        else:
            execution = await self._replace(tx, previous_execution, data=execution.data, state="ACTIVE")
        request = await self._load(tx, local_scope, "turn_request", request_key)
        if request is None:
            request = self._records.make("turn_request", common, state="ACTIVE")
            await tx.insert_record(request)
        else:
            request = await self._replace(tx, request, data=common, state="ACTIVE")
        session = await self._replace(tx, acquired, state="ACTIVE", data={
            **acquired.data, "execution_id": execution_id, "request_key": request_key,
        })
        return self._coordination(self._records.graph(execution, request, session), owned=True)

    def _lease_identity(self, lease: Lease) -> tuple[str, str, str, str] | None:
        try:
            if (isinstance(lease.fence, bool) or not isinstance(lease.fence, int) or lease.fence < 1
                    or not isinstance(lease.token, str) or not lease.token):
                return None
            value = json.loads(lease.key)
            if (not isinstance(value, list) or len(value) != 8 or value[:2] != ["state-turn", 1]
                    or isinstance(value[1], bool)
                    or value[2:4] != [self._records.namespace, self._records.tenant_id]):
                return None
            scope = TurnScopeIdentity.validate_scope(value[4])
            if self._coowned and self._sql_source(scope) is None:
                return None
            execution_id, session_key, request_key = map(_text, value[5:])
            return scope, execution_id, session_key, request_key
        except (ValueError, TypeError):
            return None

    async def _change(
        self, scope: str, execution_id: str, *, kind: str,
        lease: tuple[Lease, str, str] | None = None, duration: float | None = None,
    ) -> TurnCoordination | bool | None:
        self._writable()
        _text(scope)
        _text(execution_id)
        if (source := self._sql_source(scope)) is not None:
            full_scope = TurnScopeIdentity(self._records.namespace, self._records.tenant_id, scope)
            receipt = uuid4().hex

            async def sql_change(tx: StateTransaction) -> TurnCoordination | bool | None:
                if lease is not None:
                    owner, session_key, request_key = lease
                changed = await source._turn_transaction()._change_native_execution_receipt(
                    full_scope, kind=kind, execution_id=execution_id, receipt=receipt, duration=duration,
                    split=self._split_execution_receipts,
                    lease=None if lease is None else (session_key, request_key, owner.token, owner.fence),
                )
                return changed if kind == "renew" else changed is True

            if lease is not None:
                try:
                    turn_hex(lease[0].token, 32)
                    turn_session_address(lease[1])
                    turn_hex(lease[2], 64)
                    for record_kind, key in zip(("turn_execution", "turn_session", "turn_request"),
                                                (execution_id, lease[1], lease[2]), strict=True):
                        self._records.key(scope, record_kind, key)
                except ValueError:
                    return None if kind == "renew" else False
            try:
                return await self._mutation(sql_change, lambda: self._confirmed(
                    scope, execution_id, receipt=receipt, kind=kind,
                ))
            except SqlTurnNotOwned:
                return None if kind == "renew" else False
        graph_keys = ()
        if lease is not None:
            _, session_key, request_key = lease
            try:
                graph_keys = (
                    self._records.key(scope, "turn_execution", execution_id),
                    self._records.key(scope, "turn_session", session_key),
                    self._records.key(scope, "turn_request", request_key),
                )
            except ValueError:
                return None if kind == "renew" else False
        receipt = uuid4().hex

        async def change(tx: StateTransaction) -> TurnCoordination | bool | None:
            prefetched = None
            if lease is None:
                execution = await self._load(tx, scope, "turn_execution", execution_id)
            else:
                owner, session_key, request_key = lease
                try:
                    prefetched = await tx.get_records(graph_keys)
                except AIError as error:
                    if error.code is not ErrorCode.STORAGE_INTEGRITY_ERROR:
                        raise
                    # A batch may decode the companion rows before the anchor
                    # rejects a stale lease. Keep staged validation in that case.
                    execution = await self._load(tx, scope, "turn_execution", execution_id)
                else:
                    execution = prefetched.get(graph_keys[0])
                if execution is not None:
                    self._records.validate(execution)
                    if (execution.data["token"] != owner.token or execution.data["fence"] != owner.fence
                            or execution.data["session_key"] != session_key or execution.data["request_key"] != request_key):
                        execution = None
            if execution is None or execution.state == "RETIRED":
                return None if kind == "renew" else False
            graph = await self._graph(tx, execution, prefetched=prefetched)
            session = await tx.transition_record_lease(
                graph.session.key, expected_storage_revision=graph.session.storage_revision,
                transition=RecordLeaseTransition("guard" if kind in {"cancel", "release"} else kind,
                                                 graph.session.lease_owner, graph.session.lease_fence, duration),
            )
            if session is None:
                return None if kind == "renew" else False
            graph = replace(graph, session=session)
            if kind == "release":
                await self._retire(tx, graph, receipt=receipt, kind=kind)
                return True
            execution = await self._replace(tx, execution, data={
                **execution.data, "receipt_id": receipt, "receipt_kind": kind,
                "cancel_requested": kind == "cancel" or execution.data["cancel_requested"],
            })
            graph = self._records.graph(execution, graph.request, session)
            return True if kind == "cancel" else self._coordination(graph, owned=True)

        return await self._mutation(change, lambda: self._confirmed(
            scope, execution_id, receipt=receipt, kind=kind,
        ))

    async def renew_turn(self, lease: Lease, *, lease_seconds: float) -> TurnCoordination | None:
        self._writable()
        duration = _duration(lease_seconds)
        identity = self._lease_identity(lease)
        if identity is None:
            return None
        scope, execution_id, session_key, request_key = identity
        return await self._change(scope, execution_id, kind="renew", lease=(lease, session_key, request_key), duration=duration)

    async def release_turn(self, lease: Lease) -> bool:
        self._writable()
        identity = self._lease_identity(lease)
        if identity is None:
            return False
        scope, execution_id, session_key, request_key = identity
        return await self._change(scope, execution_id, kind="release", lease=(lease, session_key, request_key))

    async def cancel_turn(self, scope: TurnScopeIdentity, execution_id: str) -> bool:
        return await self._change(self._local_scope(scope), execution_id, kind="cancel")


def validate_turn_records(records: Sequence[StoredRecord], *, namespace: str, tenant_id: str) -> None:
    """Validate the complete source-owned admission graph in an offline snapshot."""
    codec = _TurnRecords(namespace, tenant_id)
    owned = tuple(record for record in records if record.kind in _KINDS)
    values = {record.key: codec.validate(record) for record in owned}
    if len(values) != len(owned):
        raise _integrity("duplicate_lease_record_keys")
    for record in values.values():
        if record.state != "ACTIVE":
            if record.kind == "turn_request":
                execution = values.get(codec.key(_text(record.data["scope"]), "turn_execution",
                                                _text(record.data["execution_id"])))
                if execution is None or execution.state != "RETIRED" or any(
                    execution.data[key] != record.data[key]
                    for key in ("scope", "session_key", "request_key", "request_digest", "execution_id")
                ):
                    raise _integrity("request_and_execution_receipts_disagree")
            continue
        scope = _text(record.data["scope"])
        execution = (record if record.kind == "turn_execution" else
                     values.get(codec.key(scope, "turn_execution", _text(record.data["execution_id"])) ))
        if execution is None:
            raise _integrity("active_lease_execution_missing")
        request = values.get(codec.key(scope, "turn_request", _text(execution.data["request_key"])))
        session = values.get(codec.key(scope, "turn_session", _text(execution.data["session_key"])))
        if request is None or session is None:
            raise _integrity("active_lease_request_or_session_missing")
        codec.graph(execution, request, session)


__all__ = ["ExecutionAuthority", "SourceTurnRevoked", "SourceTurnWriteFence", "StateTurnCoordination", "SqlSessionTurns", "SqlSessionTurnReader", "SessionTurnKey", "SessionTurnSegment", "CanonicalDeferredFrontier", "SessionInstructionFrontier", "decode_session_lineage", "validate_turn_records",
           "MAX_REMEMBERED_SCOPE_BYTES", "MAX_REMEMBERED_SCOPES", "decode_instruction_scopes",
           "SplitStepPin", "SplitStepSourceObservation", "SplitStepWaiting", "SqlSplitStepSource"]
