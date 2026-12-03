#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SQLite storage connection semantics."""

import asyncio
import sqlite3

import pytest
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.persistence._sql import SqlStateStore
from linktools.ai.storage import create_sql_storage_context
from sqlalchemy import event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import create_async_engine


@pytest.mark.asyncio
async def test_sqlite_storage_context_configures_checked_out_connections(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'storage.db'}")
    context = create_sql_storage_context(engine)
    try:
        await context.initialize()
        async with engine.connect() as connection:
            foreign_keys = await connection.exec_driver_sql("PRAGMA foreign_keys")
            busy_timeout = await connection.exec_driver_sql("PRAGMA busy_timeout")
            assert foreign_keys.scalar_one() == 1
            assert busy_timeout.scalar_one() == 5000
            await connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
            await connection.exec_driver_sql("PRAGMA busy_timeout=1")
        async with engine.connect() as connection:
            foreign_keys = await connection.exec_driver_sql("PRAGMA foreign_keys")
            busy_timeout = await connection.exec_driver_sql("PRAGMA busy_timeout")
            assert foreign_keys.scalar_one() == 1
            assert busy_timeout.scalar_one() == 5000
    finally:
        await context.close()
        await engine.dispose()



@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cancel", "error"])
@pytest.mark.parametrize("stage", ["cursor", "execute"])
async def test_sqlite_checkout_releases_configuration_resources_on_failure(tmp_path, monkeypatch, failure, stage) -> None:
    import aiosqlite
    from aiosqlite.context import contextmanager

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'checkout.db'}")
    context = create_sql_storage_context(engine)
    entered = asyncio.Event()
    configuration_cursors = []
    configuration_connections = []
    closed_cursors = []
    closed_connections = []
    execute = aiosqlite.Cursor.execute
    close = aiosqlite.Cursor.close
    connection_close = aiosqlite.Connection.close
    connection_execute = aiosqlite.Connection.execute
    task = None

    async def fail():
        entered.set()
        if failure == "error":
            raise sqlite3.OperationalError("configuration failed")
        await asyncio.Event().wait()

    @contextmanager
    async def allocating(connection, statement, parameters=None):
        cursor = await connection_execute(connection, statement, parameters)
        configuration_cursors.append(cursor)
        configuration_connections.append(connection)
        await fail()
        return cursor

    async def interrupt(cursor, statement, parameters=None):
        result = await execute(cursor, statement, parameters)
        if statement == "PRAGMA busy_timeout=5000":
            configuration_cursors.append(cursor)
            await fail()
        return result

    async def closing(cursor):
        try:
            return await close(cursor)
        finally:
            closed_cursors.append(cursor)

    async def closing_connection(connection):
        try:
            return await connection_close(connection)
        finally:
            closed_connections.append(connection)

    async def borrow():
        async with engine.connect():
            pass

    try:
        await context.initialize()
        async with engine.connect():
            pass
        if stage == "cursor":
            monkeypatch.setattr(aiosqlite.Connection, "execute", allocating)
        else:
            monkeypatch.setattr(aiosqlite.Cursor, "execute", interrupt)
        monkeypatch.setattr(aiosqlite.Cursor, "close", closing)
        monkeypatch.setattr(aiosqlite.Connection, "close", closing_connection)
        task = asyncio.create_task(borrow())
        await asyncio.wait_for(entered.wait(), 3)
        if failure == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(OperationalError, match="configuration failed") as raised:
                await task
            assert isinstance(raised.value.orig, sqlite3.OperationalError)
        assert configuration_cursors
        if stage == "cursor":
            assert all(connection in closed_connections for connection in configuration_connections)
        else:
            assert all(cursor in closed_cursors for cursor in configuration_cursors)
    finally:
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        await context.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_sqlite_mutations_do_not_reserve_writer_before_callback(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'writers.db'}")
    context = create_sql_storage_context(engine)
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    second_entered = asyncio.Event()

    async def first(_session) -> None:
        first_entered.set()
        await release_first.wait()

    async def second(_session) -> None:
        second_entered.set()

    try:
        await context.initialize()
        first_task = asyncio.create_task(context.run_mutation(first))
        await first_entered.wait()

        second_task = asyncio.create_task(context.run_mutation(second))
        await asyncio.wait_for(second_entered.wait(), timeout=1)
        await second_task
        assert not first_task.done()

        release_first.set()
        await first_task
    finally:
        release_first.set()
        await context.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_sqlite_mutation_log_reports_native_error_without_statement(tmp_path, caplog) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'diagnostics.db'}")
    try:
        await provision_database(engine)
        store = SqlStateStore(engine)
        await store.initialize()
        try:
            async def mutate(tx):
                await tx._execute(text("PRAGMA query_only=ON"))
                await tx._execute(text("DELETE FROM ai_state_records WHERE 0 /* private-sql-marker */"))

            with pytest.raises(AIError) as raised:
                await store.mutate(mutate)

            assert raised.value.code is ErrorCode.STORAGE_UNAVAILABLE
            original = raised.value.__cause__.orig
            assert isinstance(original, sqlite3.OperationalError)
            native_code = getattr(original, "sqlite_errorcode", None)
            native_name = getattr(original, "sqlite_errorname", None)
            if native_name is not None:
                assert native_name == "SQLITE_READONLY"
            messages = [r.getMessage() for r in caplog.records
                        if r.getMessage().startswith("SQL storage failure:")]
            assert len(messages) == 1
            assert "domain=runtime.state.group dialect=sqlite phase=body outcome=failed" in messages[0]
            assert f"sqlite_errorcode={native_code} sqlite_errorname={native_name}" in messages[0]
            assert "private-sql-marker" not in messages[0]
            assert str(original) not in messages[0]
        finally:
            await store.close()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("known_table", [True, False])
async def test_sqlite_state_unique_error_identifies_only_declared_constraint(tmp_path, caplog, known_table) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'unique.db'}")
    store = SqlStateStore(engine)
    try:
        await provision_database(engine)
        if not known_table:
            async with engine.begin() as connection:
                await connection.exec_driver_sql(
                    "CREATE TABLE private_table_marker (store_key BLOB, stream_locator TEXT, value INTEGER,"
                    " stream_key BLOB, UNIQUE(store_key, stream_locator))"
                )
        await store.initialize()
        table = "ai_state_counters" if known_table else "private_table_marker"
        insert = text(
            f"INSERT INTO {table} (store_key, stream_key, stream_locator, value) "
            "VALUES (:key, :stream, :locator, 1) /* private-sql-marker */"
        )
        params = dict(key=b"private-key", stream=b"private-stream", locator="private-locator")

        async def duplicate(tx):
            await tx._execute(insert, params)
            await tx._execute(insert, params)

        with pytest.raises(AIError) as raised:
            await store.mutate(duplicate)

        assert raised.value.code is ErrorCode.STORAGE_CONFLICT
        assert raised.value.__cause__.orig.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE
        expected = {"phase": "runtime_storage_sql_mutation", "reason": "sql_integrity_unique_conflict"}
        if known_table:
            expected.update(table="ai_state_counters", constraint_columns=["store_key", "stream_locator"])
        assert raised.value.safe_details == expected
        for private in ("private_table_marker", "private-sql-marker", "private-key", "private-stream", "private-locator"):
            assert private not in caplog.text
        if known_table:
            assert "table=ai_state_counters constraint_columns=store_key,stream_locator" in caplog.text
        else:
            assert "constraint_columns=" not in caplog.text
    finally:
        await store.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_sql_read_logs_driver_identity_without_statement(tmp_path, caplog) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'read.db'}")
    context = create_sql_storage_context(engine)
    try:
        with pytest.raises(OperationalError):
            async with context.read_connection("session.read") as connection:
                await connection.exec_driver_sql("select * from private_table_marker")
        messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith("SQL storage failure:")]
        assert len(messages) == 1
        assert "domain=session.read dialect=sqlite phase=read" in messages[0]
        assert "sqlite_errorcode=1 sqlite_errorname=SQLITE_ERROR" in messages[0]
        assert "private_table_marker" not in messages[0]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_sql_unknown_commit_keeps_original_exception_and_safe_log(tmp_path, caplog) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'commit.db'}")
    context = create_sql_storage_context(engine)
    original = sqlite3.OperationalError("private driver text")
    failure = OperationalError("private SQL", ("private parameter",), original, connection_invalidated=True)

    def fail_commit(_connection):
        raise failure

    async def write(session):
        await session.execute(text("CREATE TABLE example(id INTEGER PRIMARY KEY)"))

    try:
        await context.initialize()
        event.listen(engine.sync_engine, "commit", fail_commit)
        with pytest.raises(AIError) as raised:
            await context.run_mutation(write, domain="session.ready")
        assert raised.value.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
        assert raised.value.__cause__ is failure
        messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith("SQL storage failure:")]
        assert len(messages) == 1
        assert "domain=session.ready dialect=sqlite phase=commit outcome=unknown attempt=1" in messages[0]
        assert "connection_invalidated=True" in messages[0]
        assert "private" not in messages[0]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "driver, dialect, expected",
    [("pymysql.err", "mysql", "mysql_errno=1213"), ("asyncpg.exceptions", "postgresql", "sqlstate=40001")],
)
async def test_sql_failure_reports_driver_code_without_message(driver, dialect, expected, caplog) -> None:
    from linktools.ai.storage import MySQLDialect, PostgreSQLDialect

    module = pytest.importorskip(driver)
    engine = create_async_engine("sqlite+aiosqlite://")
    context = create_sql_storage_context(engine)
    if dialect == "mysql":
        context.dialect = MySQLDialect()
        original = module.OperationalError(1213, "private driver detail")
    else:
        context.dialect = PostgreSQLDialect()
        original = module.SerializationError("private driver detail")
    failure = OperationalError("private statement", ("private parameter",), original)
    try:
        with pytest.raises(OperationalError) as raised:
            with context.observe_failure("storage.initialize", "configure"):
                raise failure
        assert raised.value is failure
        assert expected in caplog.text
        assert "private" not in caplog.text
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_sql_failure_correlation_is_isolated_between_concurrent_operations(caplog) -> None:
    from linktools.ai.errors import error_log_scope

    engine = create_async_engine("sqlite+aiosqlite://")
    context = create_sql_storage_context(engine)

    async def read(domain, correlation_id):
        with error_log_scope(correlation_id):
            await asyncio.sleep(0)
            with pytest.raises(OperationalError):
                async with context.read_connection(domain) as connection:
                    await connection.exec_driver_sql("SELECT * FROM private_marker")

    try:
        await asyncio.gather(read("first.read", "first-id"), read("second.read", "second-id"))
        with pytest.raises(OperationalError):
            async with context.read_connection("unscoped.read") as connection:
                await connection.exec_driver_sql("SELECT * FROM private_marker")
        messages = [record.getMessage() for record in caplog.records
                    if record.getMessage().startswith("SQL storage failure:")]
        assert len(messages) == 3
        for domain, correlation_id in (
            ("first.read", "first-id"), ("second.read", "second-id"), ("unscoped.read", None),
        ):
            message, = [line for line in messages if f"domain={domain} " in line]
            assert f"correlation_id={correlation_id!r}" in message
            assert "private_marker" not in message
    finally:
        await engine.dispose()
