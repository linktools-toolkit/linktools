#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Source-owned turn authority preserves admission, expiry and unknown outcomes."""

import asyncio
from pathlib import Path

from dataclasses import replace
from hashlib import sha256
from datetime import datetime, timedelta, timezone

import pytest

from linktools.ai.storage import TurnScopeIdentity
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence.turns import StateTurnCoordination, validate_turn_records
from linktools.ai.persistence._turn_sql_schema import unoccupied_turn_route
from linktools.ai.storage import TurnAdmissionReader, TurnCoordinationBackend, TurnSessionReader
from .test_state_batch_delete_backends import _open_store as _open_base_store
from .test_state_lease_availability import _clock

pytestmark = pytest.mark.asyncio
_BACKENDS = ("memory", "sql")

_SCOPE = TurnScopeIdentity("turn-authority", "tenant", "runtime-pending-turn")


from contextlib import asynccontextmanager
from linktools.ai.persistence.state import record_key, state_store_key


@asynccontextmanager
async def _open_store(backend, root):
    async with _open_base_store(backend, root) as store:
        if backend == "sql":
            store = await store.storage_group._open_partition(state_store_key(_SCOPE.namespace, _SCOPE.tenant_id, "execution"))
        yield store


def _request(value):
    from hashlib import sha256
    return sha256(value.encode()).hexdigest()


def _owner(value):
    return _request(value)[:32]


class _RuntimeFixtureAuthority(StateTurnCoordination):
    """Exercise the exact fixed runtime route with identities from the conformance fixture."""

    async def claim_turn(self, scope, **kwargs):
        if self._sql_source(scope.scope) is not None:
            kwargs.update(session_key="session:" + kwargs["session_key"], request_key=_request(kwargs["request_key"]),
                          request_digest=_request(kwargs["request_digest"]), owner_id=_owner(kwargs["owner_id"]))
        return await super().claim_turn(scope, **kwargs)

    async def read_turn_by_session(self, scope, session_key):
        if self._sql_source(scope.scope) is not None:
            session_key = "session:" + session_key
        return await super().read_turn_by_session(scope, session_key)

    async def read_turn_by_request(self, scope, request_key):
        if self._sql_source(scope.scope) is not None:
            request_key = _request(request_key)
        return await super().read_turn_by_request(scope, request_key)

    async def read_admission_request(self, requests, scope, *, request_key, **kwargs):
        if self._sql_source(scope.scope) is not None:
            request_key = _request(request_key)
        return await super().read_admission_request(requests, scope, request_key=request_key, **kwargs)


def _backend(store):
    from linktools.ai.persistence._sql import SqlStateStore

    return _RuntimeFixtureAuthority(store, namespace="turn-authority", tenant_id="tenant",
                                    _runtime_sql=type(store) is SqlStateStore)


async def _authority_records(store, *, namespace="turn-authority", tenant_id="tenant"):
    from linktools.ai.persistence._snapshot import SnapshotLimits
    from linktools.ai.persistence._sql import SqlStateStore
    from linktools.ai.persistence.snapshots import _SnapshotCaptureBudget, _StateSnapshotReader

    records = list(await store.read(lambda tx: tx.scan_records()))
    if isinstance(store, SqlStateStore):
        records.extend(await _StateSnapshotReader(store, turn_scope=(namespace, tenant_id)).capture_turn_records(
            budget=_SnapshotCaptureBudget(SnapshotLimits(1000, 10_000_000)), page_size=100,
        ))
    return tuple(records)

def _validate_authority(records, *, namespace="turn-authority", tenant_id="tenant"):
    from linktools.ai.persistence._turn_snapshot import TURN_SNAPSHOT_KINDS, decode_turn_snapshot

    if any(record.kind in TURN_SNAPSHOT_KINDS for record in records):
        decode_turn_snapshot(records, namespace=namespace, tenant_id=tenant_id)
    else:
        validate_turn_records(records, namespace=namespace, tenant_id=tenant_id)


async def _damage_sql(store, *, execution="e", receipt_changes=None, **changes):
    from sqlalchemy import select, update

    table = store.storage_group.metadata.tables["ai_execution_records"]
    key = record_key(_SCOPE.namespace, _SCOPE.tenant_id, "execution", "execution", (execution,))
    exact = (table.c.store_key == store.store_key, table.c.key_locator == sha256(key).hexdigest(), table.c.key == key)
    async with store.context.engine.begin() as conn:
        if receipt_changes:
            current = (await conn.execute(select(table.c.turn_receipt).where(*exact))).scalar_one()
            changes["turn_receipt"] = {**current, **receipt_changes}
        assert (await conn.execute(update(table).where(*exact).values(**changes))).rowcount == 1

async def _claim(backend, *, session="s", request="r", execution="e", owner="o", digest="d", seconds=60):
    return await backend.claim_turn(_SCOPE, session_key=session, request_key=request, request_digest=digest,
                                    execution_id=execution, owner_id=owner, lease_seconds=seconds)


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_claim_replay_renew_cancel_release(tmp_path, backend):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        assert all(isinstance(authority, protocol) for protocol in
                   (TurnCoordinationBackend, TurnAdmissionReader, TurnSessionReader))
        assert await authority.read_turn_by_session(_SCOPE, "s") is None
        first = await _claim(authority)
        assert first is not None and first.lease is not None
        replay = await _claim(authority, execution="ignored", owner="ignored")
        assert replay == replace(first, lease=None)
        assert await _claim(authority, request="other", execution="other", owner="other") is None
        with pytest.raises(AIError) as caught:
            await _claim(authority, session="other", execution="other", owner="other")
        assert caught.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
        for read, identity in ((authority.read_turn, "e"), (authority.read_turn_by_request, "r"),
                               (authority.read_turn_by_session, "s")):
            assert await read(_SCOPE, identity) == replay
        assert await authority.cancel_turn(_SCOPE, "e")
        renewed = await authority.renew_turn(first.lease, lease_seconds=60.001)
        assert renewed is not None and renewed.cancel_requested
        assert renewed.lease == first.lease
        assert await authority.release_turn(first.lease)
        assert not await authority.release_turn(first.lease)
        assert await authority.renew_turn(first.lease, lease_seconds=60) is None
        assert not await authority.cancel_turn(_SCOPE, "e")
        assert await authority.read_turn_by_session(_SCOPE, "s") is None
        assert await authority.read_turn_by_request(_SCOPE, "r") is None
        assert await authority.read_turn(_SCOPE, "e") is None
        successor = await _claim(authority, execution="e2", owner="o2")
        assert successor is not None and successor.lease.fence == first.lease.fence + 1
        assert not await authority.release_turn(first.lease)
        assert await authority.cancel_turn(_SCOPE, "e2")
        records = await _authority_records(store)
        _validate_authority(records, namespace="turn-authority", tenant_id="tenant")


async def test_sql_idle_turn_claim_samples_clock_only_for_the_new_expiry(tmp_path, monkeypatch):
    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        first = await _claim(authority)
        assert first is not None and first.lease is not None
        assert await authority.release_turn(first.lease)

        clock_reads = 0
        stamp = datetime(2030, 1, 1, tzinfo=timezone.utc)

        def clock():
            nonlocal clock_reads
            clock_reads += 1
            return stamp

        _clock(monkeypatch, store, "sql", clock)
        second = await _claim(authority, request="second", execution="second", owner="second", seconds=60)
        assert second is not None and second.lease is not None
        assert second.lease.fence == first.lease.fence + 1
        assert clock_reads == 1
        records = await _authority_records(store)
        session = next(record for record in records if record.kind in {"turn_session", "turn_admission"}
                       and record.state == "ACTIVE")
        assert session.lease_expires_at == stamp + timedelta(seconds=60)
        _validate_authority(records, namespace="turn-authority", tenant_id="tenant")


async def _expire(store, *, session):
    from sqlalchemy import update
    from linktools.ai.persistence._sql import SqlStateStore

    if isinstance(store, SqlStateStore):
        slot = store.storage_group.metadata.tables["ai_execution_records"]
        async with store.context.engine.begin() as conn:
            await conn.execute(update(slot).where(
                slot.c.store_key == store.store_key, slot.c.turn_occupied_route == session.encode("utf-8"),
            ).values(turn_expiry=datetime(2000, 1, 1, tzinfo=timezone.utc)))
        return
    async def expire(tx):
        for record in await tx.scan_records():
            if record.kind in {"turn_session", "turn_admission"} and record.data["session_key"] == session:
                assert await tx.replace_record(replace(record, storage_revision=record.storage_revision + 1,
                                                       lease_expires_at=datetime(2000, 1, 1, tzinfo=timezone.utc)),
                                               expected_storage_revision=record.storage_revision)
    await store.mutate(expire)


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_cross_session_request_reclamation_retires_both_old_generations(tmp_path, backend):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        old1 = await _claim(authority, session="s1", request="r1", execution="e1", owner="o1")
        old2 = await _claim(authority, session="s2", request="r2", execution="e2", owner="o2")
        await _expire(store, session="s1")
        await _expire(store, session="s2")
        assert await authority.read_turn_by_session(_SCOPE, "s1") is None
        if backend == "sql":
            before = await _authority_records(store)
            with pytest.raises(AIError) as caught:
                await _claim(authority, session="s1", request="r2", execution="e3", owner="o3", digest="new")
            assert caught.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
            assert await _authority_records(store) == before
            assert await authority.read_turn(_SCOPE, "e1") is None
            assert await authority.read_turn(_SCOPE, "e2") is None
            return
        claimed = await _claim(authority, session="s1", request="r2", execution="e3", owner="o3", digest="new")
        assert claimed is not None and claimed.lease is not None
        assert await authority.read_turn_by_session(_SCOPE, "s2") is None
        assert await authority.read_turn_by_request(_SCOPE, "r1") is None
        assert await authority.read_turn_by_request(_SCOPE, "r2") == replace(claimed, lease=None)
        assert await authority.read_turn(_SCOPE, "e1") is None
        assert await authority.read_turn(_SCOPE, "e2") is None
        assert not await authority.release_turn(old1.lease)
        assert not await authority.release_turn(old2.lease)
        records = await _authority_records(store)
        assert len(records) == 7
        _validate_authority(records, namespace="turn-authority", tenant_id="tenant")


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_milliseconds_are_rounded_up_without_renewing_reads(tmp_path, monkeypatch, backend):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        stamp = datetime(2030, 1, 1, tzinfo=timezone.utc)
        _clock(monkeypatch, store, backend, lambda: stamp)
        claim = await _claim(authority, seconds=60.0001)
        before = await _authority_records(store)
        await authority.read_turn_by_session(_SCOPE, "s")
        assert await _authority_records(store) == before
        session = next(record for record in before if record.kind in {"turn_session", "turn_admission"})
        assert session.lease_expires_at == stamp + timedelta(seconds=60, milliseconds=1)
        assert claim.lease is not None


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("operation", ("claim", "renew", "cancel", "release"))
async def test_state_turn_commit_unknown_is_confirmed_by_original_receipt(tmp_path, monkeypatch, backend, operation):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        first = None if operation == "claim" else await _claim(authority)
        mutation = store.mutate
        attempted = 0
        unknown = AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
        async def lose_response(callback):
            nonlocal attempted
            attempted += 1
            await mutation(callback)
            raise unknown
        with monkeypatch.context() as patch:
            patch.setattr(store, "mutate", lose_response)
            if operation == "claim":
                result = await _claim(authority)
                assert result.lease is not None and result.execution_id == "e"
            elif operation == "renew":
                result = await authority.renew_turn(first.lease, lease_seconds=90)
                assert result.lease == first.lease
            elif operation == "cancel":
                assert await authority.cancel_turn(_SCOPE, "e") is True
            else:
                assert await authority.release_turn(first.lease) is True
        assert attempted == 1
        records = await _authority_records(store)
        assert len(records) == (1 if backend == "sql" else 3)
        _validate_authority(records, namespace="turn-authority", tenant_id="tenant")


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("committed", (False, True))
async def test_state_turn_unknown_without_matching_receipt_stays_unknown(tmp_path, monkeypatch, backend, committed):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        first = await _claim(authority)
        before = await _authority_records(store)
        mutation = store.mutate
        unknown = AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
        attempted = 0
        async def uncertain(callback):
            nonlocal attempted
            attempted += 1
            if committed:
                assert await mutation(callback) is None
            raise unknown
        with monkeypatch.context() as patch:
            patch.setattr(store, "mutate", uncertain)
            with pytest.raises(AIError) as caught:
                await _claim(authority, request="other", execution="other", owner="other")
        assert caught.value is unknown and attempted == 1
        assert await authority.read_turn_by_session(_SCOPE, "s") == replace(first, lease=None)
        after = await _authority_records(store)
        assert tuple(replace(record, storage_revision=0) for record in after) == tuple(
            replace(record, storage_revision=0) for record in before
        )


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("missing", ("turn_execution", "turn_request", "turn_session"))
async def test_state_turn_reachable_broken_edges_are_never_idle(tmp_path, backend, missing):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        await _claim(authority)
        async def damage(tx):
            record = next(record for record in await tx.scan_records() if record.kind == missing)
            await tx.delete_record(record.key)
        if backend == "sql":
            if missing == "turn_session":
                key = record_key(_SCOPE.namespace, _SCOPE.tenant_id, "execution", "execution", ("e",))
                await _damage_sql(store, turn_occupied_route=unoccupied_turn_route(sha256(key).hexdigest()))
            elif missing == "turn_execution":
                await _damage_sql(store, key_locator="f" * 64)
            else:
                await _damage_sql(store, turn_request_route=b"damaged")
        else:
            await store.mutate(damage)
        reader, identity = ((authority.read_turn_by_request, "r") if missing == "turn_session"
                            else (authority.read_turn_by_session, "s"))
        with pytest.raises(AIError) as caught:
            await reader(_SCOPE, identity)
        assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        with pytest.raises(AIError):
            _validate_authority(await _authority_records(store),
                                  namespace="turn-authority", tenant_id="tenant")


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_renews_during_observation_without_combining_generations(tmp_path, monkeypatch, backend):
    from contextvars import Context

    from sqlalchemy import text

    from linktools.ai.persistence._split_turn_anchor import SplitSessionTurnTransactions

    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        first = await _claim(authority)
        if backend == "sql":
            async with store.context.engine.connect() as connection:
                await connection.execute(text("PRAGMA journal_mode=WAL"))
            observe = SplitSessionTurnTransactions.read
            calls = 0

            async def racing(tx, **kwargs):
                nonlocal calls
                result = await observe(tx, **kwargs)
                if kwargs["route"] != "session":
                    return result
                calls += 1
                # An independent writer must not inherit the reader's snapshot.
                assert await asyncio.create_task(
                    authority.renew_turn(first.lease, lease_seconds=90), context=Context(),
                ) is not None
                return result

            with monkeypatch.context() as patch:
                patch.setattr(SplitSessionTurnTransactions, "read", racing)
                assert await authority.read_turn_by_session(_SCOPE, "s") == replace(first, lease=None)
            assert calls == 1
        else:
            read = store.read
            calls = 0

            async def racing(callback):
                nonlocal calls
                calls += 1
                result = await read(callback)
                if calls == 2:
                    assert await authority.renew_turn(first.lease, lease_seconds=90) is not None
                return result

            with monkeypatch.context() as patch:
                patch.setattr(store, "read", racing)
                assert await authority.read_turn_by_session(_SCOPE, "s") == replace(first, lease=None)
            assert calls == 6


async def test_state_turn_independent_sql_connections_choose_one_session_winner(tmp_path):
    from linktools.ai.persistence._sql import SqlStateStore
    async with _open_store("sql", tmp_path / "sql") as store:
        other = SqlStateStore(store.context.engine, store_key=store.store_key)
        await other.initialize()
        try:
            left, right = _backend(store), _backend(other)
            results = await asyncio.gather(
                _claim(left, request="one", execution="one", owner="one"),
                _claim(right, request="two", execution="two", owner="two"),
            )
            assert sum(result is not None for result in results) == 1
            winner = next(result for result in results if result is not None)
            assert await right.read_turn_by_session(_SCOPE, "s") == replace(winner, lease=None)
            records = await _authority_records(store)
            assert len(records) == 1
        finally:
            await other.close()


@pytest.mark.parametrize("operation", ("claim", "reclaim", "renew", "cancel", "release"))
async def test_state_turn_sql_commit_then_lost_transport_confirms_exact_receipt(tmp_path, monkeypatch, operation):
    from sqlalchemy.ext.asyncio import AsyncSessionTransaction
    from linktools.ai.storage import SqlTransactionDisposition, SqlTransactionPhase
    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        first = None if operation == "claim" else await _claim(authority)
        if operation == "reclaim":
            assert await authority.release_turn(first.lease)
        exit_transaction = AsyncSessionTransaction.__aexit__
        classify = store.context.dialect.classify_transaction_error
        lost = OSError("commit reply lost")
        commits = 0
        async def committed_without_reply(transaction, kind, error, traceback):
            nonlocal commits
            result = await exit_transaction(transaction, kind, error, traceback)
            if kind is None and commits == 0:
                commits += 1
                raise lost
            return result
        def disposition(error, *, phase, connection_invalidated):
            if error is lost and phase is SqlTransactionPhase.COMMIT:
                return SqlTransactionDisposition.COMMIT_UNKNOWN
            return classify(error, phase=phase, connection_invalidated=connection_invalidated)
        with monkeypatch.context() as patch:
            patch.setattr(AsyncSessionTransaction, "__aexit__", committed_without_reply)
            patch.setattr(store.context.dialect, "classify_transaction_error", disposition)
            if operation == "claim":
                result = await _claim(authority)
                assert result.lease is not None
            elif operation == "reclaim":
                result = await _claim(authority, owner="new")
                assert result.lease is not None and result.owner_id == _owner("new")
                assert result.lease != first.lease
            elif operation == "renew":
                result = await authority.renew_turn(first.lease, lease_seconds=90)
                assert result.lease == first.lease
            elif operation == "cancel":
                assert await authority.cancel_turn(_SCOPE, "e")
            else:
                assert await authority.release_turn(first.lease)
        assert commits == 1
        records = await _authority_records(store)
        assert len(records) == 1
        execution = next(record for record in records if record.kind in {"turn_execution", "turn_admission"})
        assert execution.data["receipt_kind"] == ("claim" if operation == "reclaim" else operation)
        _validate_authority(records, namespace="turn-authority", tenant_id="tenant")


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("damage", ("state", "receipt_kind", "claim_receipt", "cancel_without_flag", "format"))
async def test_state_turn_impossible_receipts_are_never_absence(tmp_path, backend, damage):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        await _claim(authority)
        async def corrupt(tx):
            record = next(record for record in await tx.scan_records() if record.kind in {"turn_execution", "turn_admission"})
            data = dict(record.data)
            state = record.state
            if damage == "state":
                state = "RETIRED"
            elif damage == "receipt_kind":
                data["receipt_kind"] = "release"
            elif damage == "claim_receipt":
                data["receipt_id"] = "unrelated"
            elif damage == "cancel_without_flag":
                data["receipt_kind"] = "cancel"
            else:
                data["format"] = 1.0
            assert await tx.replace_record(replace(record, storage_revision=record.storage_revision + 1,
                                                   data=data, state=state),
                                           expected_storage_revision=record.storage_revision)
        if backend == "sql":
            if damage == "state":
                await _damage_sql(store, turn_request_route=b"damaged")
            elif damage == "receipt_kind":
                await _damage_sql(store, receipt_changes={"receipt_kind": "release"})
            elif damage == "claim_receipt":
                await _damage_sql(store, receipt_changes={"receipt_id": "f" * 32})
            elif damage == "cancel_without_flag":
                await _damage_sql(store, receipt_changes={"receipt_kind": "cancel"})
            else:
                await _damage_sql(store, turn_fence=0)
        else:
            await store.mutate(corrupt)
        with pytest.raises(AIError) as caught:
            await authority.read_turn(_SCOPE, "e")
        assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        with pytest.raises(AIError):
            _validate_authority(await _authority_records(store),
                                  namespace="turn-authority", tenant_id="tenant")


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_failed_dual_retirement_rolls_back_every_old_edge(tmp_path, monkeypatch, backend):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        await _claim(authority, session="s1", request="r1", execution="e1", owner="o1")
        await _claim(authority, session="s2", request="r2", execution="e2", owner="o2")
        await _expire(store, session="s1")
        await _expire(store, session="s2")
        before = await _authority_records(store)
        retire = authority._retire
        attempted = 0
        unavailable = AIError(ErrorCode.STORAGE_UNAVAILABLE)
        async def failed(tx, graph, **changes):
            nonlocal attempted
            attempted += 1
            if attempted == 2:
                raise unavailable
            return await retire(tx, graph, **changes)
        with monkeypatch.context() as patch:
            if backend == "sql":
                from linktools.ai.persistence._sql_transaction import _SqlTransaction
                original = _SqlTransaction._execute

                async def failed_sql(tx, statement, parameters=None):
                    nonlocal attempted
                    if statement.is_update and statement.table.name == "ai_execution_records":
                        attempted += 1
                        if attempted == 2:
                            raise unavailable
                    return await original(tx, statement, parameters)

                patch.setattr(_SqlTransaction, "_execute", failed_sql)
            else:
                patch.setattr(authority, "_retire", failed)
            with pytest.raises(AIError) as caught:
                await _claim(authority, session="s1", request="r3" if backend == "sql" else "r2",
                             execution="e3", owner="o3")
        assert caught.value is unavailable
        assert await _authority_records(store) == before


async def test_state_turn_sql_observation_clock_expiry_and_failure_preserve_source(tmp_path, monkeypatch):
    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        await _claim(authority)
        before = await _authority_records(store)
        session = next(record for record in before if record.kind in {"turn_session", "turn_admission"})
        from sqlalchemy import literal
        from sqlalchemy.ext.asyncio import AsyncSession

        with monkeypatch.context() as patch:
            patch.setattr(store.context.dialect, "read_snapshot_time_expression",
                          lambda: literal(session.lease_expires_at.isoformat()))
            assert await authority.read_turn_by_session(_SCOPE, "s") is None
        unavailable = AIError(ErrorCode.STORAGE_UNAVAILABLE)
        execute = AsyncSession.execute
        async def failed(connection, statement, *args, **kwargs):
            if "observed_at" in str(statement):
                raise unavailable
            return await execute(connection, statement, *args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(AsyncSession, "execute", failed)
            with pytest.raises(AIError) as caught:
                await authority.read_turn_by_request(_SCOPE, "r")
        assert caught.value is unavailable
        assert await _authority_records(store) == before


async def test_postgres_snapshot_clock_uses_the_anchor_statement_time():
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql

    from linktools.ai.storage import PostgreSQLDialect

    clock = PostgreSQLDialect()
    statement = select(clock.read_snapshot_time_expression().label("observed_at"))
    assert str(statement.compile(dialect=postgresql.dialect())) == "SELECT statement_timestamp() AS observed_at"


async def test_sql_observation_respects_a_custom_dialect_clock(tmp_path, monkeypatch):
    from linktools.ai.storage import SQLiteDialect

    class CustomClockDialect(SQLiteDialect):
        async def database_now(self, session):
            return datetime(2100, 1, 1, tzinfo=timezone.utc)

        def read_snapshot_time_expression(self):
            pytest.fail("a custom dialect must not be opted into the built-in snapshot clock")

    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        assert await _claim(authority) is not None
        monkeypatch.setattr(store.context, "dialect", CustomClockDialect())
        assert await authority.read_turn_by_session(_SCOPE, "s") is None


async def test_state_turn_sql_observer_cancellation_waits_for_clock_and_releases_connection(tmp_path, monkeypatch):
    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        await _claim(authority)
        before = await _authority_records(store)
        from sqlalchemy.ext.asyncio import AsyncSession

        execute = AsyncSession.execute
        entered, release = asyncio.Event(), asyncio.Event()
        async def delayed(connection, statement, *args, **kwargs):
            if "observed_at" in str(statement):
                entered.set()
                await release.wait()
            return await execute(connection, statement, *args, **kwargs)
        observer = None
        with monkeypatch.context() as patch:
            patch.setattr(AsyncSession, "execute", delayed)
            try:
                observer = asyncio.create_task(authority.read_turn_by_session(_SCOPE, "s"))
                await asyncio.wait_for(entered.wait(), 5)
                observer.cancel()
                await asyncio.sleep(0)
                assert not observer.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(observer, 5)
                assert store.context.engine.pool.checkedout() == 0
            finally:
                release.set()
                if observer is not None:
                    if not observer.done():
                        observer.cancel()
                    await asyncio.gather(observer, return_exceptions=True)
        assert await _authority_records(store) == before


async def test_sql_admission_rechecks_an_expired_snapshot_after_concurrent_renewal(tmp_path, monkeypatch):
    from sqlalchemy import text

    async with _open_store("sql", tmp_path / "sql") as store:
        async with store.context.engine.connect() as connection:
            await connection.execute(text("PRAGMA journal_mode=WAL"))
        authority = _backend(store)
        initial = datetime.now(timezone.utc)
        sampled = initial
        _clock(monkeypatch, store, "sql", lambda: sampled)

        async def clock(session):
            return sampled

        monkeypatch.setattr(store.context.dialect, "database_now", clock)
        from sqlalchemy import literal
        from linktools.ai.persistence import _sql_transaction
        monkeypatch.setattr(_sql_transaction, "_initial_turn_deadline", lambda _dialect, duration: literal(sampled + duration))
        monkeypatch.setattr(store.context.dialect, "read_snapshot_time_expression", lambda: literal(sampled))
        claim = await _claim(authority, seconds=60)
        snapshotted, proceed = asyncio.Event(), asyncio.Event()
        receipt_reads = 0

        class MissingReceipt:
            state_store = store

            async def get(self, scope, key, *, tenant_id):
                nonlocal receipt_reads
                await store.read(lambda tx: tx.scan_records())
                receipt_reads += 1
                if receipt_reads == 1:
                    snapshotted.set()
                    await proceed.wait()

        lookup = asyncio.create_task(authority.read_admission_request(
            MissingReceipt(), _SCOPE, idempotency_scope="session.resume", idempotency_key="r", request_key="r",
        ))
        try:
            await asyncio.wait_for(snapshotted.wait(), 5)
            sampled = initial + timedelta(seconds=30)
            assert await authority.renew_turn(claim.lease, lease_seconds=60) == claim
            sampled = initial + timedelta(seconds=61)
            assert receipt_reads == 1
        finally:
            proceed.set()
            receipt, observed = await asyncio.wait_for(lookup, 5)
        assert receipt is None and observed == replace(claim, lease=None)
        assert receipt_reads == 2


async def test_state_turn_sql_cross_session_reclamation_with_two_initial_snapshots(tmp_path, monkeypatch):
    from linktools.ai.persistence._sql_transaction import _SqlTransaction
    from linktools.ai.persistence._sql import SqlStateStore
    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        await _claim(authority, session="s1", request="r1", execution="e1", owner="o1")
        await _claim(authority, session="s2", request="r2", execution="e2", owner="o2")
        await _expire(store, session="s1")
        await _expire(store, session="s2")
        other = SqlStateStore(store.context.engine, store_key=store.store_key)
        await other.initialize()
        ready = asyncio.Event()
        arrived = set()
        read = _SqlTransaction._execute
        async def initial_snapshot(tx, statement, parameters=None):
            value = await read(tx, statement, parameters)
            task = asyncio.current_task()
            if "replay_turn_receipt" in str(statement) and task not in arrived:
                arrived.add(task)
                if len(arrived) == 2:
                    ready.set()
                await asyncio.wait_for(ready.wait(), 5)
            return value
        tasks = []
        try:
            with monkeypatch.context() as patch:
                patch.setattr(_SqlTransaction, "_execute", initial_snapshot)
                tasks = [asyncio.create_task(_claim(authority, session="s1", request="r2", execution="e3", owner="o3")),
                         asyncio.create_task(_claim(_backend(other), session="s2", request="r1", execution="e4", owner="o4"))]
                results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)
            assert len(results) == 2
            assert all(isinstance(result, AIError) and result.code is ErrorCode.IDEMPOTENCY_CONFLICT for result in results)
            assert await authority.read_turn_by_session(_SCOPE, "s1") is None
            assert await authority.read_turn_by_session(_SCOPE, "s2") is None
            records = await _authority_records(store)
            assert len(records) == 2
            _validate_authority(records, namespace="turn-authority", tenant_id="tenant")
        finally:
            ready.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await other.close()


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_expiry_never_renews_cancels_or_releases_old_owner(tmp_path, backend):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        first = await _claim(authority)
        await _expire(store, session="s")
        before = await _authority_records(store)
        assert await authority.renew_turn(first.lease, lease_seconds=60) is None
        assert await authority.cancel_turn(_SCOPE, "e") is False
        assert await authority.release_turn(first.lease) is False
        assert await _authority_records(store) == before


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_fence_is_scoped_and_full_lease_identity_is_required(tmp_path, backend):
    import json
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        left = await _claim(authority)
        right = await authority.claim_turn(TurnScopeIdentity('turn-authority', "tenant", "route-owner"), session_key="s", request_key="r", request_digest="d",
                                           execution_id="e", owner_id="route-origin-and-generation", lease_seconds=60)
        assert left.lease.fence == right.lease.fence == 1
        wrong_key = replace(left.lease, key=right.lease.key)
        wrong_token = replace(left.lease, token=right.lease.token)
        wrong_fence = replace(left.lease, fence=left.lease.fence + 1)
        bool_fence = replace(left.lease, fence=True)
        foreign = json.loads(left.lease.key)
        foreign[3] = "other-tenant"
        foreign_lease = replace(left.lease, key=json.dumps(foreign))
        altered_session = json.loads(left.lease.key)
        altered_session[-2] = "other-session"
        altered_request = json.loads(left.lease.key)
        altered_request[-1] = "other-request"
        for lease in (
            wrong_key, wrong_token, wrong_fence, bool_fence, foreign_lease,
            replace(left.lease, key=json.dumps(altered_session)),
            replace(left.lease, key=json.dumps(altered_request)),
        ):
            assert not await authority.release_turn(lease)
            assert await authority.renew_turn(lease, lease_seconds=60) is None
        assert await authority.read_turn_by_session(_SCOPE, "s") == replace(left, lease=None)
        assert await authority.read_turn_by_session(TurnScopeIdentity('turn-authority', "tenant", "route-owner"), "s") == replace(right, lease=None)
        assert await authority.read_turn_by_session(TurnScopeIdentity('turn-authority', "tenant", "unrelated"), "s") is None


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_never_borrows_an_existing_read_or_mutation_scope(tmp_path, backend):
    from linktools.ai.persistence.state import StateTransactionNestingError
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        await _claim(authority)
        before = await _authority_records(store)
        async def rejected(tx):
            with pytest.raises(StateTransactionNestingError):
                await authority.read_turn_by_session(_SCOPE, "s")
            with pytest.raises(StateTransactionNestingError):
                await authority.cancel_turn(_SCOPE, "e")
        for invoke in (store.read, store.mutate):
            await invoke(rejected)
            assert await _authority_records(store) == before


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("failure", ("cas", "cancel_after_batch"))
async def test_state_turn_retirement_batch_failure_preserves_every_edge(tmp_path, monkeypatch, backend, failure):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        claimed = await _claim(authority)
        before = await _authority_records(store)
        async def transaction_type(tx):
            return type(tx)
        cls = await store.mutate(transaction_type)
        original = cls.replace_records
        batches = []
        async def fail_retirement(tx, replacements):
            values = tuple(replacements)
            if {value.record.kind for value in values} == {"turn_session", "turn_request", "turn_execution"}:
                batches.append(values)
                if failure == "cas":
                    values = tuple(replace(value, expected_storage_revision=value.expected_storage_revision + 1,
                                           record=replace(value.record, storage_revision=value.record.storage_revision + 1))
                                   if value.record.kind == "turn_request" else value for value in values)
                    return await original(tx, values)
                await original(tx, values)
                raise asyncio.CancelledError
            return await original(tx, values)
        with monkeypatch.context() as patch:
            if backend == "sql":
                from sqlalchemy import false
                from linktools.ai.persistence._split_turn_anchor import SplitSessionTurnTransactions

                fence = SplitSessionTurnTransactions._fence
                execute = cls._execute
                attempts = 0

                def fail_cas(rows, *args, **kwargs):
                    nonlocal attempts
                    attempts += 1
                    statement = fence(rows, *args, **kwargs)
                    return statement.where(false()) if attempts == 2 else statement

                async def fail_cancel(tx, statement, parameters=None):
                    nonlocal attempts
                    result = await execute(tx, statement, parameters)
                    if statement.is_update and statement.table.name == "ai_execution_records":
                        attempts += 1
                        if attempts == 2:
                            raise asyncio.CancelledError
                    return result

                if failure == "cas":
                    patch.setattr(SplitSessionTurnTransactions, "_fence", fail_cas)
                    assert not await authority.release_turn(claimed.lease)
                    assert attempts == 2
                else:
                    patch.setattr(cls, "_execute", fail_cancel)
                    with pytest.raises(asyncio.CancelledError):
                        await authority.release_turn(claimed.lease)
                    assert attempts == 2
            else:
                patch.setattr(cls, "replace_records", fail_retirement)
                with pytest.raises(AIError if failure == "cas" else asyncio.CancelledError) as caught:
                    await authority.release_turn(claimed.lease)
                if failure == "cas":
                    assert caught.value.code is ErrorCode.STORAGE_CONFLICT
        if backend != "sql":
            assert batches
        assert await _authority_records(store) == before
        assert await authority.read_turn(_SCOPE, "e") == replace(claimed, lease=None)
        assert await authority.release_turn(claimed.lease)


async def test_state_turn_sqlite_known_graph_statement_budgets(tmp_path):
    from collections import Counter
    from sqlalchemy import event

    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        counts = Counter()
        def count(connection, cursor, statement, parameters, context, executemany):
            counts[statement.lstrip().split(None, 1)[0].upper()] += 1
        engine = store.context.engine.sync_engine
        event.listen(engine, "before_cursor_execute", count)
        try:
            first = await _claim(authority)
            assert first is not None and first.lease is not None
            assert counts["SELECT"] <= 3 and counts["INSERT"] <= 2 and counts["UPDATE"] <= 2
            counts.clear()
            assert await authority.read_turn_by_session(_SCOPE, "s") == replace(first, lease=None)
            assert counts["SELECT"] == 1 and counts["BEGIN"] == 1 and counts["UPDATE"] == 0
            counts.clear()
            assert await authority.renew_turn(first.lease, lease_seconds=60) == first
            # One indexed authority read, then two guarded writes with inline source time.
            assert counts["SELECT"] == 1 and counts["BEGIN"] == 1 and counts["UPDATE"] == 2
            counts.clear()
            assert await authority.release_turn(first.lease)
            assert counts["SELECT"] == 1 and counts["BEGIN"] == 1 and counts["UPDATE"] == 2
        finally:
            event.remove(engine, "before_cursor_execute", count)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("expired", (False, True))
async def test_recover_logical_turn_with_fresh_owner_after_release_or_expiry(
    tmp_path: Path, backend: str, expired: bool,
) -> None:
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        first = await _claim(authority)
        assert first is not None and first.lease is not None
        assert await _claim(authority, owner="new") == replace(first, lease=None)
        if expired:
            await _expire(store, session="s")
        else:
            assert await authority.release_turn(first.lease)
        recovered = await _claim(authority, owner="new")
        assert recovered is not None and recovered.lease is not None
        assert recovered.execution_id == first.execution_id
        assert recovered.owner_id == (_owner("new") if backend == "sql" else "new") and recovered.lease != first.lease
        assert recovered.lease.fence > first.lease.fence
        assert await authority.renew_turn(first.lease, lease_seconds=60) is None
        assert not await authority.release_turn(first.lease)
        assert await authority.read_turn(_SCOPE, "e") == replace(recovered, lease=None)
        assert await authority.cancel_turn(_SCOPE, "e")
        cancelled = await authority.renew_turn(recovered.lease, lease_seconds=60)
        assert cancelled is not None and cancelled.cancel_requested
        assert cancelled.owner_id == recovered.owner_id
        assert not await authority.release_turn(first.lease)
        records = await _authority_records(store)
        _validate_authority(records, namespace="turn-authority", tenant_id="tenant")


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_state_turn_sort_reuses_identity_across_pages_and_snapshot(tmp_path, backend):
    from linktools.ai.persistence import PersistenceDomain
    from linktools.ai.persistence._snapshot_validation import validate_snapshot_domain
    from linktools.ai.persistence.codec import decode_record, encode_record
    from linktools.ai.persistence.state import RecordQuery

    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        for index in range(3):
            claim = await _claim(authority, session=f"s{index}", request=f"r{index}",
                                 execution=f"e{index}", owner=f"o{index}")
            assert claim is not None and claim.lease is not None
            assert await authority.read_turn_by_request(_SCOPE, f"r{index}") == replace(claim, lease=None)
        records = await _authority_records(store)
        assert all(record.sort_key == record.key for record in records)
        if backend == "sql":
            assert await store.read(lambda tx: tx.scan_records()) == ()
        for kind in (() if backend == "sql" else ("turn_session", "turn_request", "turn_execution")):
            expected = tuple(sorted((record for record in records if record.kind == kind),
                                    key=lambda record: record.key))
            observed = []
            after = None
            while True:
                page = await store.read(lambda tx: tx.list_records(RecordQuery(
                    kind=kind, limit=1,
                    after_sort_key=None if after is None else after.sort_key,
                    after_key=None if after is None else after.key,
                )))
                if not page:
                    break
                observed.extend(page)
                after = page[-1]
            assert tuple(observed) == expected
        restored = tuple(decode_record(encode_record(record)) for record in records)
        assert restored == records
        validate_snapshot_domain(
            namespace="turn-authority", tenant_id="tenant", domain=PersistenceDomain.EXECUTION,
            records=restored, facts=(), operations=(), sequences={},
        )
        invalid = (replace(restored[0], sort_key=b"not-its-identity"), *restored[1:])
        with pytest.raises(AIError) as caught:
            validate_snapshot_domain(
                namespace="turn-authority", tenant_id="tenant", domain=PersistenceDomain.EXECUTION,
                records=invalid, facts=(), operations=(), sequences={},
            )
        assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("field", ("namespace", "tenant_id"))
async def test_state_turn_rejects_foreign_scope_without_mutation(tmp_path, backend, field):
    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        foreign = replace(_SCOPE, **{field: "other"})
        identity = dict(session_key="s", request_key="r", request_digest="d",
                        execution_id="e", owner_id="o")
        with pytest.raises(AIError) as caught:
            authority.enter(foreign, **identity)
        assert caught.value.code is ErrorCode.STORAGE_OWNER_MISMATCH
        for action in (
            lambda: authority.claim_turn(foreign, **identity, lease_seconds=60),
            lambda: authority.read_turn(foreign, "e"),
            lambda: authority.read_turn_by_request(foreign, "r"),
            lambda: authority.read_turn_by_session(foreign, "s"),
            lambda: authority.cancel_turn(foreign, "e"),
        ):
            with pytest.raises(AIError) as caught:
                await action()
            assert caught.value.code is ErrorCode.STORAGE_OWNER_MISMATCH
        assert await _authority_records(store) == ()


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_pending_turn_uses_local_scope_with_maximum_namespace_and_compound_keys(tmp_path, backend):
    from linktools.ai.persistence.coordination import PendingTurnCoordination

    namespace, tenant = '"' * 64, '"' * 64
    request_key = "s" * 128 + ":" + "k" * 128
    session_key = "request:" + request_key
    async with _open_base_store(backend, tmp_path / backend) as store:
        if backend == "sql":
            store = await store.storage_group._open_partition(state_store_key(namespace, tenant, "execution"))
            request_key = _request(request_key)
            session_key = "request:" + request_key
        authority = StateTurnCoordination(store, namespace=namespace, tenant_id=tenant, _runtime_sql=(backend == "sql"))
        coordinator = PendingTurnCoordination(None, authority, namespace=namespace, tenant_id=tenant)
        lifetime = coordinator.enter(session_key=session_key, request_key=request_key,
                                     request_digest=_request("digest") if backend == "sql" else "digest",
                                     execution_id="e" * 64, owner_id=_owner("owner") if backend == "sql" else "owner")
        async with lifetime as owner:
            records = await _authority_records(store, namespace=namespace, tenant_id=tenant)
            assert len(records) == (1 if backend == "sql" else 3)
            assert {record.data["scope"] for record in records} == {"runtime-pending-turn"}
            _validate_authority(records, namespace=namespace, tenant_id=tenant)
            assert await coordinator.read_owner("e" * 64, tenant_id=tenant) == replace(owner, lease=None)
            assert await authority.renew_turn(owner.lease, lease_seconds=60) == owner
        assert await coordinator.read_owner("e" * 64, tenant_id=tenant) is None


@pytest.mark.parametrize("backend", _BACKENDS)
async def test_turn_reader_rejects_oversize_local_scope_with_matching_addresses(tmp_path, backend):
    from linktools.ai.persistence.state import record_key, scope_key

    async with _open_store(backend, tmp_path / backend) as store:
        authority = _backend(store)
        scope = replace(_SCOPE, scope="é" * 64)
        owner = await authority.claim_turn(scope, session_key="session:" + "s" * 128,
                                          request_key="r" * 257, request_digest="digest",
                                          execution_id="e", owner_id="o", lease_seconds=60)
        assert await authority.read_turn(scope, "e") == replace(owner, lease=None)
        records = await _authority_records(store)
        _validate_authority(records, namespace=scope.namespace, tenant_id=scope.tenant_id)
        invalid_scope = scope.scope + "x"
        invalid_records = []
        for record in records:
            identity = record.data[{"turn_session": "session_key", "turn_request": "request_key", "turn_slot": "session_key",
                                    "turn_execution": "execution_id", "turn_admission": "execution_id"}[record.kind]]
            key = record_key(scope.namespace, scope.tenant_id, "execution", record.kind,
                                    [invalid_scope, identity])
            invalid_records.append(replace(
                record, key=key, sort_key=key,
                scope_key=scope_key(scope.namespace, scope.tenant_id, "execution", "turn", "scope", (invalid_scope,)),
                data={**record.data, "scope": invalid_scope},
            ))
        with pytest.raises(AIError) as caught:
            _validate_authority(invalid_records, namespace=scope.namespace, tenant_id=scope.tenant_id)
        assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


async def test_sql_companion_decode_failure_requires_a_matching_live_lease(tmp_path, monkeypatch):
    import json

    async with _open_store("sql", tmp_path / "sql") as store:
        authority = _backend(store)
        retired = await _claim(authority, session="retired", request="retired", execution="retired")
        assert retired is not None and retired.lease is not None
        assert await authority.release_turn(retired.lease)
        current = await _claim(authority)
        assert current is not None and current.lease is not None
        await _damage_sql(store, receipt_changes={"receipt_kind": "release"})
        missing = json.loads(current.lease.key)
        missing[5] = "absent-execution"
        for lease in (
            retired.lease,
            replace(current.lease, key=json.dumps(missing)),
            replace(current.lease, token="f" * 32),
        ):
            assert await authority.renew_turn(lease, lease_seconds=60) is None
            assert not await authority.release_turn(lease)
        for operation in (
            lambda: authority.renew_turn(current.lease, lease_seconds=60),
            lambda: authority.release_turn(current.lease),
        ):
            with pytest.raises(AIError) as caught:
                await operation()
            assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
