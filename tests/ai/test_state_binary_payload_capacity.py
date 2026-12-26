#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The MySQL State BLOB fails before SQL, without changing other dialects."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import mysql, postgresql, sqlite

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import build_sql_schema_metadata
from linktools.ai.persistence._sql_state_rows import _record_insert_rows
from linktools.ai.persistence.state import RecordReplacement
from linktools.ai.storage import SQLiteDialect
from linktools.ai.storage._dialects import column_type_matches

from .test_state_batch_delete_backends import _record
from .test_state_group_record_batch import _database


def test_mysql_only_state_blob_declares_ordinary_binary_capacity() -> None:
    metadata = build_sql_schema_metadata()
    column = metadata.tables["ai_state_records"].c.payload_bytes
    mysql_dialect = mysql.dialect()
    conn = SimpleNamespace(dialect=mysql_dialect)
    assert column.type.compile(dialect=mysql_dialect) == "BLOB"
    assert column_type_matches(conn, expected=column, actual={"type": mysql.BLOB()})
    assert not column_type_matches(conn, expected=column, actual={"type": mysql.TEXT()})
    assert column.type.compile(dialect=postgresql.dialect()) == "BYTEA"
    assert column.type.compile(dialect=sqlite.dialect()) == "BLOB"
    assert metadata.tables["ai_messages"].c.message.type.compile(dialect=mysql_dialect) == "LONGBLOB"
    record = replace(_record(1), payload_bytes=b"x" * 65_535)
    assert _record_insert_rows("ai_state_records", (record,), b"store", dialect="mysql")[0]["payload_bytes"] == record.payload_bytes
    larger = replace(record, payload_bytes=b"y" * 65_536)
    assert _record_insert_rows("ai_state_records", (larger,), b"store", dialect="postgresql")[0]["payload_bytes"] == larger.payload_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("insert", "immutable", "replace"))
async def test_mysql_state_rejects_oversized_bytes_without_partial_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    original = _record(1)
    oversized = replace(_record(2), payload_bytes=b"x" * 65_536)
    async with _database(tmp_path / "state.db") as (_, store, _):
        if operation == "replace":
            await store.mutate(lambda tx: tx.insert_records((original, oversized)))
        async def write(tx):
            with monkeypatch.context() as patch:
                patch.setattr(SQLiteDialect, "name", property(lambda self: "mysql"))
                if operation == "immutable":
                    await tx.insert_immutable_records((original, oversized))
                elif operation == "insert":
                    await tx.insert_records((original, oversized))
                else:
                    await tx.replace_records((
                        RecordReplacement(replace(original, storage_revision=1), 0),
                        RecordReplacement(replace(oversized, storage_revision=1), 0),
                    ))

        with pytest.raises(AIError) as caught:
            await store.mutate(write)
        assert caught.value.code is ErrorCode.STORAGE_PAYLOAD_TOO_LARGE
        assert caught.value.safe_details["size_bytes"] == 65_536
        assert not caught.value.retryable
        if operation != "replace":
            assert await store.read(lambda tx: tx.get_record(original.key)) is None
            await store.mutate(lambda tx: tx.insert_record(oversized))
        assert await store.read(lambda tx: tx.get_record(oversized.key)) == oversized
