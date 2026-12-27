#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""State preserves raw key ordering on the MySQL text-column layout."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import mysql, sqlite
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.migrate import build_sql_schema_metadata, provision_database
from linktools.ai.persistence._sql_state_rows import _record_query_statement
from linktools.ai.persistence._sql import SqlStateStore
from linktools.ai.persistence.state import RecordQuery
from linktools.ai.storage._dialects import column_type_matches

from ._metrics_server_test_helpers import _mysql_server, _server_database
from .test_state_batch_delete_backends import _record


def test_mysql_text_column_roundtrips_encoded_binary_and_pages_by_raw_bytes() -> None:
    metadata = build_sql_schema_metadata()
    dialect = mysql.dialect()
    column = metadata.tables["ai_state_records"].c.sort_key
    raw = b"\x00" + b"\xff" * 600 + b"\x10"
    assert column_type_matches(SimpleNamespace(dialect=dialect), expected=column, actual={"type": mysql.LONGTEXT()})
    impl = column.type.dialect_impl(dialect)
    assert impl.bind_processor(dialect)(raw) == raw.hex()
    assert impl.result_processor(dialect, None)(raw.hex()) == raw
    bound = (column == raw).compile(dialect=dialect)
    assert next(iter(bound._bind_processors.values()))(raw) == raw.hex()
    query = RecordQuery(kind="task_graph", after_sort_key=raw, limit=1)
    stmt = _record_query_statement(metadata, b"store", query, dialect="mysql")
    mysql_sql = str(stmt.compile(dialect=dialect))
    assert "UNHEX(CONVERT(ai_state_records.sort_key USING ascii))" in mysql_sql
    assert "sort_key >" in mysql_sql and "ORDER BY" in mysql_sql
    assert "UNHEX" not in str(stmt.compile(dialect=sqlite.dialect()))


@pytest.mark.asyncio
async def test_mysql_text_sort_key_keeps_both_long_prefix_rows_in_byte_order(_mysql_server) -> None:
    with _server_database(_mysql_server) as (_, command):
        socket = next(value.split("=", 1)[1] for value in command if value.startswith("--socket="))
        engine = create_async_engine(URL.create(
            "mysql+asyncmy", username="root", database=command[-1],
            query={"unix_socket": socket, "charset": "utf8mb4"},
        ))
        store = SqlStateStore(engine)
        try:
            await provision_database(engine)
            await store.initialize()
            prefix = bytes((0, 39, 92, 255)) + b"\xff" * 600
            first = replace(_record(1), kind="sample", sort_key=prefix + b"\x00")
            second = replace(_record(2), kind="sample", sort_key=prefix + b"\xff")
            trailing_zero = replace(_record(3), kind="sample", sort_key=first.sort_key + b"\x00")
            await store.mutate(lambda tx: tx.insert_records((second, trailing_zero, first)))
            async def read(query):
                return await store.read(lambda tx: tx.list_records(query))

            query = RecordQuery(kind="sample", sort_key_prefix=prefix, limit=1)
            for expected in (first, trailing_zero, second):
                assert await read(query) == (expected,)
                query = replace(query, after_sort_key=expected.sort_key, after_key=expected.key)
            assert await read(query) == ()
        finally:
            await store.close()
            await engine.dispose()
