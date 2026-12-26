#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Overlapping content-read roles keep one physical owner and exact partitions."""

from dataclasses import replace
import hashlib
from pathlib import Path

import pytest

from linktools.ai.persistence import _sql_state_rows
from linktools.ai.persistence._archive import ContentRecord, archive_scope_key
from linktools.ai.persistence.state import StoredRecord, record_key, active_state_scope

from .test_state_group_record_batch import _database, _key, _record


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_count", (0, 1, 40))
async def test_content_read_overlap_preserves_current_owner_and_missing_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_count: int,
) -> None:
    async with _database(tmp_path / "overlap.db") as (_, first, second):
        owners = tuple(replace(_record(f"owner-{index}"), data={"body": "x" * 65536, "index": index})
                       for index in range(owner_count))
        common = owners[-1].key if owners else _key("extra-only")
        extra = _record("extra", key=common)
        foreign = replace(extra, data={"partition": "second"})
        await first.mutate(lambda tx: tx.insert_records(owners or (extra,)))
        await second.mutate(lambda tx: tx.insert_record(foreign))
        _, content = await first.storage_group.open_archive(create=True)
        missing = _key("missing")
        decoded = []
        original = _sql_state_rows._record_from_row

        def capture(row):
            value = original(row)
            decoded.append((row["store_key"], value.key))
            return value

        monkeypatch.setattr(_sql_state_rows, "_record_from_row", capture)

        async def read(group):
            values = await active_state_scope().record_reader.read_content_references(
                owner_store=first, owner_keys=(*(record.key for record in owners), missing) if owners else (),
                content_store=content, content_scope_key=archive_scope_key("overlap", "tenant"),
                content_paths=tuple(("unused", str(index)) for index in range(16)),
                additional_records={first: (common, missing), second: (common, missing)},
            )
            first_tx, second_tx = group.transaction(first), group.transaction(second)
            assert await first_tx.get_record(common) == (owners[-1] if owners else extra)
            assert await second_tx.get_record(common) == foreign
            assert first_tx.cached_records((missing,)) == {missing: None}
            assert second_tx.cached_records((missing,)) == {missing: None}
            if owners:
                assert values[first] == {record.key: record for record in owners}
            before = len(decoded)
            await group.get_records({first: (common, missing), second: (common, missing)})
            assert len(decoded) == before

        await first.storage_group.read_many((first, second, content), read)
        assert decoded.count((first.store_key, common)) == 1
        assert decoded.count((second.store_key, common)) == 1


@pytest.mark.asyncio
async def test_large_additional_batch_keeps_typed_payload_route(tmp_path: Path) -> None:
    async with _database(tmp_path / "payload.db") as (_, first, _second):
        _, archive = await first.storage_group.open_archive(create=True)
        body = b"canonical payload"
        value = ContentRecord("execution-payload", hashlib.sha256(body).hexdigest(), len(body), "raw", body=body)
        key = record_key("overlap", "tenant", "archive", "archive_content", (value.identity,))
        payload = StoredRecord(key, archive_scope_key("overlap", "tenant"), None, "archive_content",
                               value.identity.encode(), None, 0, None, 0, None, value.to_json(), payload_bytes=body)
        owners = tuple(_record(f"owner-{index}") for index in range(32))
        await archive.mutate(lambda tx: tx.insert_records((*owners, payload)))

        async def read(group):
            await active_state_scope().record_reader.read_content_references(
                owner_store=archive, owner_keys=tuple(record.key for record in owners), content_store=archive,
                content_scope_key=archive_scope_key("overlap", "tenant"), content_paths=(("unused",),),
                additional_records={archive: (*(record.key for record in owners), key)},
            )
            tx = group.transaction(archive)
            assert await tx.get_record(key) == payload
            assert await tx.get_records(tuple(record.key for record in owners)) == {
                record.key: record for record in owners}

        await first.storage_group.read_many((archive,), read)


@pytest.mark.asyncio
async def test_cached_owner_reads_declared_payload_by_key_in_same_snapshot(tmp_path: Path) -> None:
    from sqlalchemy import event

    async with _database(tmp_path / "warm.db") as (engine, owner, _):
        _, archive = await owner.storage_group.open_archive(create=True)
        scope = archive_scope_key("overlap", "tenant")
        body = b"canonical payload"
        content = ContentRecord("execution-payload", hashlib.sha256(body).hexdigest(), len(body), "raw", body=body)
        key = record_key("overlap", "tenant", "archive", "archive_content", (content.identity,))
        payload = StoredRecord(key, scope, None, "archive_content", content.identity.encode(), None,
                               0, None, 0, None, content.to_json(), payload_bytes=body)
        missing_identity = "execution-payload:" + hashlib.sha256(b"missing").hexdigest()
        record = replace(_record("owner"), data={
            "argument": {"$execution_payload": content.identity},
            "result": {"$execution_payload": content.identity},
            "missing": {"$execution_payload": missing_identity},
        })
        await owner.mutate(lambda tx: tx.insert_record(record))
        await archive.mutate(lambda tx: tx.insert_record(payload))
        statements = []

        def capture(_connection, _cursor, statement, _parameters, _context, _many) -> None:
            if statement.startswith(("SELECT", "WITH")):
                statements.append(statement)

        async def read(group):
            assert await group.transaction(owner).get_record(record.key) == record
            event.listen(engine.sync_engine, "before_cursor_execute", capture)
            try:
                kwargs = dict(
                    owner_store=owner, owner_keys=(record.key,),
                    content_store=archive, content_scope_key=scope,
                    content_paths=tuple((name, "$execution_payload") for name in ("argument", "result", "missing")),
                )
                reader = active_state_scope().record_reader
                assert await reader.read_content_references(**kwargs) == {owner: {record.key: record}, archive: {key: payload}}
                assert await reader.read_content_references(**kwargs) == {owner: {record.key: record}, archive: {key: payload}}
            finally:
                event.remove(engine.sync_engine, "before_cursor_execute", capture)

        await owner.storage_group.read_many((owner, archive), read)
        assert len(statements) == 1
        assert "FROM ai_messages" in statements[0]
        assert "ai_state_records" not in statements[0]


@pytest.mark.asyncio
async def test_cold_custom_owner_keeps_declared_content_in_same_read(tmp_path: Path) -> None:
    from sqlalchemy import event

    async with _database(tmp_path / "cold.db") as (engine, owner, _):
        _, archive = await owner.storage_group.open_archive(create=True)
        scope = archive_scope_key("overlap", "tenant")
        payloads = []
        for body in (b"custom path body", b"canonical path reused by a custom owner"):
            content = ContentRecord("execution-payload", hashlib.sha256(body).hexdigest(),
                                    len(body), "raw", body=body)
            key = record_key("overlap", "tenant", "archive", "archive_content", (content.identity,))
            payloads.append(StoredRecord(key, scope, None, "archive_content", content.identity.encode(), None,
                                         0, None, 0, None, content.to_json(), payload_bytes=body))
        record = replace(_record("owner"), data={
            "argument": {"$execution_payload": payloads[0].sort_key.decode()},
            "value": {"payload": {"fields": {"result": {
                "fields": {"content": {"$execution_payload": payloads[1].sort_key.decode()}},
            }}}},
        })
        await owner.mutate(lambda tx: tx.insert_record(record))
        await archive.mutate(lambda tx: tx.insert_records(payloads))
        statements = []

        def capture(_connection, _cursor, statement, _parameters, _context, _many) -> None:
            if statement.startswith(("SELECT", "WITH")):
                statements.append(statement)

        async def read(group):
            reader = active_state_scope().record_reader
            assert await reader.read_content_references(
                owner_store=owner, owner_keys=(record.key,), content_store=archive, content_scope_key=scope,
                content_paths=(("argument", "$execution_payload"),
                               ("value", "payload", "fields", "result", "fields", "content", "$execution_payload")),
            ) == {owner: {record.key: record}, archive: {payload.key: payload for payload in payloads}}
            assert await group.transaction(owner).get_record(record.key) == record
            for payload in payloads:
                assert await group.transaction(archive).get_record(payload.key) == payload

        event.listen(engine.sync_engine, "before_cursor_execute", capture)
        try:
            await owner.storage_group.read_many((owner, archive), read)
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", capture)
        assert len(statements) == 1
