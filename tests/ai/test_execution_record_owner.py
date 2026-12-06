#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution lifecycle and exact request receipts share a physical owner."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.contracts import ExecutionCancelRequestCommit
from linktools.ai.persistence._record_owner import record_owner_table
from linktools.ai.persistence.state import RecordQuery, RecordReplacement, record_key

from .test_execution_recorded_data import _configured
from .test_state_group_record_batch import _database, _record


def _address(domain: str, kind: str, *identity: str) -> bytes:
    return record_key("owner-split", "tenant", domain, kind, identity)


@pytest.mark.asyncio
async def test_execution_owner_batches_exclude_custom_and_other_domain_records(tmp_path: Path) -> None:
    execution = replace(_record("execution", key=_address("execution", "execution", "run")),
                        kind="execution", state="STARTED", subject_id="execution")
    receipt = replace(_record("execution-receipt", key=_address("execution", "idempotency", "scope", "request")),
                      kind="idempotency", scope_key=b"scope", subject_id="request")
    evaluation = replace(receipt, key=_address("evaluation", "idempotency", "scope", "request"),
                         sort_key=b"evaluation")
    opaque = replace(receipt, key=b"opaque", sort_key=b"opaque")
    assert record_owner_table(execution.key) == record_owner_table(receipt.key) == "ai_execution_records"
    assert record_owner_table(evaluation.key) == record_owner_table(opaque.key) == "ai_state_records"
    async with _database(tmp_path / "owner.db") as (engine, store, _):
        await store.mutate(lambda tx: tx.insert_records((evaluation, opaque)))
        writes = []

        def capture(_connection, _cursor, statement, _parameters, _context, _many) -> None:
            if statement.startswith(("INSERT", "UPDATE")):
                writes.append(statement)

        event.listen(engine.sync_engine, "before_cursor_execute", capture)
        try:
            await store.mutate(lambda tx: tx.insert_records((execution, receipt)))
            updated = (replace(execution, state="DONE", storage_revision=1),
                       replace(receipt, state="SUCCEEDED", storage_revision=1))
            await store.mutate(lambda tx: tx.replace_records(tuple(
                RecordReplacement(record, 0) for record in updated)))
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", capture)

        assert len(writes) == 2
        assert all("ai_execution_records" in statement for statement in writes)
        keys = (execution.key, receipt.key, evaluation.key, opaque.key)
        assert await store.read(lambda tx: tx.get_records(keys)) == {
            record.key: record for record in (*updated, evaluation, opaque)
        }
        query = RecordQuery(kind="idempotency", scope_key=b"scope")
        expected = (evaluation, updated[1], opaque)
        assert await store.read(lambda tx: tx.list_records(query)) == expected
        assert await store.read(lambda tx: tx.read_record_subjects(
            scope_key=b"scope", kind="idempotency", subject_ids=("request",))) == expected

        tables = store.storage_group.metadata.tables
        assert not any(name.endswith("_sha256") for name in tables["ai_state_records"].c.keys())
        async with engine.connect() as connection:
            for owner, records in (("ai_state_records", (evaluation, opaque)),
                                   ("ai_execution_records", updated)):
                table = tables[owner]
                physical = (await connection.execute(select(table.c.key).where(table.c.store_key == store.store_key))).scalars()
                assert set(physical) == {record.key for record in records}

@pytest.mark.asyncio
@pytest.mark.parametrize(("address_kind", "identity", "wrong_kind"), (
    ("execution", ("run",), "probe"),
    ("execution", ("run",), "idempotency"),
    ("idempotency", ("scope", "request"), "execution"),
))
async def test_execution_owner_rejects_a_record_whose_kind_disagrees_with_its_address(
    tmp_path: Path, address_kind: str, identity: tuple[str, ...], wrong_kind: str,
) -> None:
    key = _address("execution", address_kind, *identity)
    record = replace(_record("mismatched", key=key), kind=wrong_kind)
    async with _database(tmp_path / "owner.db") as (_, store, _):
        with pytest.raises(AIError) as rejected:
            await store.mutate(lambda tx: tx.insert_record(record))
        assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        with pytest.raises(AIError) as rejected:
            await store.mutate(lambda tx: tx.insert_immutable_records((record,)))
        assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert await store.read(lambda tx: tx.get_record(key)) is None

        valid = replace(record, kind=address_kind)
        await store.mutate(lambda tx: tx.insert_record(valid))
        changed = replace(record, storage_revision=1)
        with pytest.raises(AIError) as rejected:
            await store.mutate(lambda tx: tx.replace_records((RecordReplacement(changed, 0),)))
        assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert await store.read(lambda tx: tx.list_records(RecordQuery(kind=address_kind))) == (valid,)


@pytest.mark.asyncio
async def test_record_cas_preserves_fresh_data_and_honors_cancel_on_stale_owner(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'record-cas.db'}")
    try:
        await provision_database(engine)
        async with Persistence.open("record-cas", storage=PersistenceStorage.sql(engine), tenant_id="tenant") as state:
            repository = state.execution.executions
            initial = replace(_configured(), recorded_data={"refs": [], "count": 0})
            await repository.create_execution(initial)
            stale = await repository.get_observed("execution", tenant_id="tenant")
            assert stale is not None
            finished_at = stale.value.updated_at + timedelta(seconds=1)
            reads = []

            def capture(_connection, _cursor, statement, _parameters, _context, _many) -> None:
                if statement.lstrip().upper().startswith("SELECT"):
                    reads.append(statement)

            async def update(owner, fn):
                return await repository.state_store.mutate(
                    lambda tx: repository.update_recorded_data_in_transaction(
                        tx, "execution", tenant_id="tenant", producer_generation=1,
                        update=fn, observed=owner, updated_at=finished_at,
                    )
                )

            event.listen(engine.sync_engine, "before_cursor_execute", capture)
            try:
                first = await update(stale, lambda _: {"refs": ["first"], "count": 1})
            finally:
                event.remove(engine.sync_engine, "before_cursor_execute", capture)
            assert first is not None and first.value.recorded_data == {"refs": ["first"], "count": 1}
            assert not reads
            assert first.value.updated_at == finished_at

            # The function is a no-op on the supplied snapshot, but not on the committed state.
            second = await update(stale, lambda data: (
                {"refs": ["first", "second"], "count": 2} if data["refs"] else data
            ))
            assert second is not None and second.value.recorded_data == {"refs": ["first", "second"], "count": 2}
            await repository.request_cancel(ExecutionCancelRequestCommit(
                "execution", second.value.revision, second.value.event_seq, "cancel", second.value.updated_at,
            ))
            assert await update(second, lambda _: {"refs": ["must-not-append"], "count": 3}) is None
            final = await repository.get("execution", tenant_id="tenant")
            assert final is not None and final.status is ExecutionStatus.CANCELLING
            assert final.recorded_data == second.value.recorded_data
    finally:
        await engine.dispose()
