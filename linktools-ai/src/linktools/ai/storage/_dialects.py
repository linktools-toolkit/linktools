#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vendor-specific SQLAlchemy column types, statements, and engine configuration."""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

from linktools.core import environ

from ..core import JsonValue, canonical_json_bytes
from ..errors import AIError, ErrorCode

SqlValue: TypeAlias = str | int | bool | bytes | datetime | None
_logger = environ.get_logger("ai.storage.dialects")
_SQL_DELETE_RETURNING_BATCH_LIMIT = 64
_SQLITE_BUSY_TIMEOUT_MS = 5000


class _SqliteCursor(Protocol):
    def execute(self, statement: str) -> object: ...

    def close(self) -> None: ...


class _SqliteConnection(Protocol):
    def cursor(self) -> _SqliteCursor: ...


class _SqliteEventValue(Protocol):
    pass


if TYPE_CHECKING:
    import aiosqlite

    from collections.abc import Mapping, Sequence

    from sqlalchemy import (
        CHAR,
        BigInteger,
        Column,
        Index,
        LargeBinary,
        String,
        Table,
    )
    from sqlalchemy.dialects.postgresql import Insert as PostgreSQLInsert
    from sqlalchemy.dialects.sqlite import Insert as SQLiteInsert
    from sqlalchemy.engine import Connection, RowMapping
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
    from sqlalchemy.sql.base import ColumnCollection
    from sqlalchemy.sql.elements import ColumnElement


@dataclass(frozen=True, slots=True)
class InsertResult:
    inserted: bool
    row_id: "int | None" = None
    conflict_row: "Mapping[str, object] | None" = None


class IntegrityViolationKind(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    UNIQUE_CONFLICT = "unique_conflict"
    FOREIGN_KEY = "foreign_key"
    CHECK = "check"
    UNKNOWN = "unknown"


class SqlErrorKind(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    INTEGRITY = "integrity"
    RETRYABLE_TRANSACTION = "retryable_transaction"
    DATABASE = "database"
    UNKNOWN = "unknown"


class SqlTransactionPhase(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    BODY = "body"
    COMMIT = "commit"


class SqlTransactionDisposition(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    RETRYABLE_ABORTED = "retryable_aborted"
    NONRETRYABLE_ABORTED = "nonretryable_aborted"
    COMMIT_UNKNOWN = "commit_unknown"


@runtime_checkable
class SqlAlchemyDialect(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def single_writer(self) -> bool: ...

    @property
    def prefer_update_executemany(self) -> bool: ...

    async def configure_engine(self, engine: "AsyncEngine") -> None: ...

    async def begin_consistent_read(self, session: "AsyncSession") -> None: ...

    async def database_now(self, session: "AsyncSession") -> datetime: ...

    async def database_current_time(self, session: "AsyncSession") -> datetime: ...

    def set_json_member(self, column: "ColumnElement", key: str, value: JsonValue) -> "ColumnElement": ...

    async def insert_ignore_conflict(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        index_elements: "Sequence[str]",
        conflict_columns: "Sequence[str]" = (),
    ) -> InsertResult: ...

    async def insert_ignore_conflict_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        index_elements: "Sequence[str]",
    ) -> int | None:
        """Return the inserted count, or None when conflicts cannot be distinguished."""
        ...

    async def insert_ignore_conflict_many_returning(
        self, session: "AsyncSession", *, table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]", index_elements: "Sequence[str]",
        returning: "Sequence[str]",
    ) -> "Sequence[Mapping[str, SqlValue]] | None":
        """Return inserted identities; None means unsupported and no statement ran."""
        ...

    async def insert_immutable_many(
        self, session: "AsyncSession", *, table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]", index_elements: "Sequence[str]",
        conflict_column: str,
    ) -> None:
        """Insert exact immutable rows; a mismatch requires transaction rollback."""
        ...

    async def upsert(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        set_values: "Mapping[str, SqlValue]",
        index_elements: "Sequence[str]",
    ) -> None: ...

    async def upsert_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        set_columns: "Sequence[str]",
        index_elements: "Sequence[str]",
    ) -> None: ...

    async def upsert_increment(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        column: str,
        index_elements: "Sequence[str]",
        step: int = 1,
        identity_columns: "Sequence[str]" = (),
    ) -> int: ...

    async def upsert_increment_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        column: str,
        index_elements: "Sequence[str]",
        returning_key: str,
        identity_columns: "Sequence[str]" = (),
    ) -> "Mapping[SqlValue, int]": ...

    async def delete_returning(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        where: "ColumnElement[bool]",
        returning: "Sequence[str]",
    ) -> "tuple[RowMapping, ...]": ...

    def classify_integrity_error(
        self, error: BaseException
    ) -> IntegrityViolationKind: ...

    def classify_transaction_error(
        self,
        error: BaseException,
        *,
        phase: SqlTransactionPhase,
        connection_invalidated: bool,
    ) -> SqlTransactionDisposition: ...


class SQLiteDialect:
    def set_json_member(self, column: "ColumnElement", key: str, value: JsonValue) -> "ColumnElement":
        """Set one top-level JSON member without reserializing siblings in Python."""
        from sqlalchemy import func

        path = "$." + canonical_json_bytes(key).decode("utf-8")
        return func.json_set(column, path, func.json(canonical_json_bytes(value).decode("utf-8")))

    @property
    def name(self) -> str:
        return "sqlite"

    @property
    def single_writer(self) -> bool:
        return self.name == "sqlite"

    @property
    def prefer_update_executemany(self) -> bool:
        return False

    async def configure_engine(self, engine: "AsyncEngine") -> None:
        if self.single_writer:
            await configure_sqlite_engine(engine)

    async def begin_consistent_read(self, session: "AsyncSession") -> None:
        if self.single_writer:
            from sqlalchemy import text

            await session.execute(text("BEGIN"))
            return
        await session.connection(
            execution_options={"isolation_level": "REPEATABLE READ"}
        )

    def write_audit_time_expression(self) -> "ColumnElement[str] | ColumnElement[datetime]":
        """The existing SQL audit timestamp (not necessarily a lease clock)."""
        return self._database_now_expression()

    async def database_now(self, session: "AsyncSession") -> datetime:
        return await self._read_database_time(session, self._database_now_expression())

    async def database_current_time(self, session: "AsyncSession") -> datetime:
        """Read current time independently of transaction-start timestamps."""
        return await self._read_database_time(session, self._database_current_time_expression())

    def _database_current_time_expression(self) -> "ColumnElement[str] | ColumnElement[datetime]":
        return self._database_now_expression()

    def read_snapshot_time_expression(self) -> "ColumnElement[str] | ColumnElement[datetime]":
        return self._database_now_expression()

    async def _read_database_time(
        self, session: "AsyncSession", expression: "ColumnElement[str] | ColumnElement[datetime]",
    ) -> datetime:
        from sqlalchemy import select

        _logger.debug("SQL authoritative time queried: dialect=%s", self.name)
        return self.decode_database_time(await session.scalar(select(expression)))

    def decode_database_time(self, value: object) -> datetime:
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql_storage", "reason": "database_timestamp_invalid"},
                ) from error
        if not isinstance(value, datetime):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "database_timestamp_type_invalid"},
            )
        return (
            value.replace(tzinfo=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )

    def _database_now_expression(self) -> "ColumnElement[str]":
        from sqlalchemy import func

        return func.strftime("%Y-%m-%dT%H:%M:%f", "now")

    def _insert(self, table: "Table") -> "SQLiteInsert | PostgreSQLInsert":
        from sqlalchemy.dialects.sqlite import insert

        return insert(table)

    async def insert_ignore_conflict(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        index_elements: "Sequence[str]",
        conflict_columns: "Sequence[str]" = (),
    ) -> InsertResult:
        statement = (
            self._insert(table)
            .values(dict(values))
            .on_conflict_do_nothing(index_elements=list(index_elements))
            .returning(table.c.id)
        )
        row = (await session.execute(statement)).first()
        return InsertResult(row is not None, None if row is None else int(row[0]))

    async def insert_ignore_conflict_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        index_elements: "Sequence[str]",
    ) -> int | None:
        if not rows:
            return None

        statement = (
            self._insert(table)
            .values([dict(row) for row in rows])
            .on_conflict_do_nothing(index_elements=list(index_elements))
        )
        result = await session.execute(statement)
        return result.rowcount if result.rowcount >= 0 else None

    async def insert_ignore_conflict_many_returning(
        self, session: "AsyncSession", *, table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]", index_elements: "Sequence[str]",
        returning: "Sequence[str]",
    ) -> "Sequence[Mapping[str, SqlValue]] | None":
        if not rows:
            return ()
        statement = (self._insert(table).values([dict(row) for row in rows])
                     .on_conflict_do_nothing(index_elements=list(index_elements))
                     .returning(*(table.c[name] for name in returning)))
        return (await session.execute(statement)).mappings().all()

    def _immutable_match(
        self, table: "Table", incoming: "ColumnCollection", columns: "Sequence[str]",
    ) -> "ColumnElement[bool]":
        from sqlalchemy import JSON, LargeBinary, String, Text, and_, cast, func

        comparisons = []
        for name in columns:
            current, candidate = table.c[name], incoming[name]
            if isinstance(current.type, JSON):
                current, candidate = cast(current, Text), cast(candidate, Text)
            if isinstance(current.type, String):
                if self.name == "postgresql":
                    current, candidate = func.convert_to(current, "UTF8"), func.convert_to(candidate, "UTF8")
                else:
                    current, candidate = cast(current, LargeBinary), cast(candidate, LargeBinary)
            comparisons.append(current.is_not_distinct_from(candidate))
        return and_(*comparisons)

    async def insert_immutable_many(
        self, session: "AsyncSession", *, table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]", index_elements: "Sequence[str]",
        conflict_column: str,
    ) -> None:
        if not rows:
            return
        statement = self._insert(table).values([dict(row) for row in rows])
        statement = statement.on_conflict_do_update(
            index_elements=list(index_elements),
            set_={conflict_column: table.c[conflict_column]},
            where=self._immutable_match(table, statement.excluded, tuple(rows[0])),
        )
        result = await session.execute(statement)
        if result.rowcount != len(rows):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "immutable_upsert_row_count_mismatch"},
            )

    async def upsert(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        set_values: "Mapping[str, SqlValue]",
        index_elements: "Sequence[str]",
    ) -> None:
        statement = (
            self._insert(table)
            .values(dict(values))
            .on_conflict_do_update(
                index_elements=list(index_elements),
                set_=dict(set_values),
            )
        )
        await session.execute(statement)

    async def upsert_increment(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        column: str,
        index_elements: "Sequence[str]",
        step: int = 1,
        identity_columns: "Sequence[str]" = (),
    ) -> int:
        from sqlalchemy import func

        value_column = table.c[column]
        insert_values = dict(values)
        insert_values[column] = step
        set_values = {column: value_column + step}
        if "updated_at" in table.c:
            set_values["updated_at"] = func.current_timestamp()
        insert_statement = self._insert(table).values(insert_values)
        statement = (
            insert_statement
            .on_conflict_do_update(
                index_elements=list(index_elements),
                set_=set_values,
                where=(self._immutable_match(table, insert_statement.excluded, identity_columns)
                       if identity_columns else None),
            )
            .returning(value_column)
        )
        result = (await session.execute(statement)).scalar_one_or_none()
        if result is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "immutable_upsert_value_missing"},
            )
        return int(result)

    async def upsert_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        set_columns: "Sequence[str]",
        index_elements: "Sequence[str]",
    ) -> None:
        if not rows:
            return

        insert_statement = self._insert(table).values([dict(row) for row in rows])
        statement = insert_statement.on_conflict_do_update(
            index_elements=list(index_elements),
            set_={column: insert_statement.excluded[column] for column in set_columns},
        )
        await session.execute(statement)

    async def upsert_increment_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        column: str,
        index_elements: "Sequence[str]",
        returning_key: str,
        identity_columns: "Sequence[str]" = (),
    ) -> "Mapping[SqlValue, int]":
        if not rows:
            return {}

        value_column = table.c[column]
        insert_statement = self._insert(table).values([dict(row) for row in rows])
        set_values = {column: value_column + insert_statement.excluded[column]}
        if "updated_at" in table.c:
            from sqlalchemy import func

            set_values["updated_at"] = func.current_timestamp()
        statement = insert_statement.on_conflict_do_update(
            index_elements=list(index_elements),
            set_=set_values,
            where=(self._immutable_match(table, insert_statement.excluded, identity_columns)
                   if identity_columns else None),
        ).returning(table.c[returning_key], value_column)
        result = (await session.execute(statement)).all()
        if identity_columns and len(result) != len(rows):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "immutable_batch_upsert_return_count_mismatch"},
            )
        _logger.debug(
            "SQL batch executed: backend=%s operation=reserve_sequences "
            "batch_size=%s statement_count=1",
            self.name,
            len(rows),
        )
        return {row[0]: int(row[1]) for row in result}

    async def delete_returning(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        where: "ColumnElement[bool]",
        returning: "Sequence[str]",
    ) -> "tuple[RowMapping, ...]":
        from sqlalchemy import delete

        columns = [table.c[column] for column in returning]
        statement = delete(table).where(where).returning(*columns)
        return tuple((await session.execute(statement)).mappings().all())

    def classify_integrity_error(self, error: BaseException) -> IntegrityViolationKind:
        import sqlite3

        try:
            code = _original_sql_error(error).sqlite_errorcode
        except AttributeError:
            return IntegrityViolationKind.UNKNOWN
        if code in (
            sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY,
            sqlite3.SQLITE_CONSTRAINT_UNIQUE,
            sqlite3.SQLITE_CONSTRAINT_ROWID,
        ):
            return IntegrityViolationKind.UNIQUE_CONFLICT
        if code == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
            return IntegrityViolationKind.FOREIGN_KEY
        if code == sqlite3.SQLITE_CONSTRAINT_CHECK:
            return IntegrityViolationKind.CHECK
        return IntegrityViolationKind.UNKNOWN

    def classify_transaction_error(
        self,
        error: BaseException,
        *,
        phase: SqlTransactionPhase,
        connection_invalidated: bool,
    ) -> SqlTransactionDisposition:
        return _classify_transaction_error(error, phase, connection_invalidated)


class PostgreSQLDialect(SQLiteDialect):
    def set_json_member(self, column: "ColumnElement", key: str, value: JsonValue) -> "ColumnElement":
        from sqlalchemy import JSON, Text, bindparam, cast, func
        from sqlalchemy.dialects.postgresql import JSONB, array

        return cast(func.jsonb_set(
            cast(column, JSONB), array([key], type_=Text()),
            cast(bindparam(None, canonical_json_bytes(value).decode("utf-8"), type_=Text()), JSONB),
        ), JSON)

    @property
    def name(self) -> str:
        return "postgresql"

    def _database_now_expression(self) -> "ColumnElement[datetime]":
        from sqlalchemy import func

        return func.now()

    def _database_current_time_expression(self) -> "ColumnElement[datetime]":
        from sqlalchemy import func

        return func.clock_timestamp()

    def read_snapshot_time_expression(self) -> "ColumnElement[datetime]":
        from sqlalchemy import func

        return func.statement_timestamp()

    def _insert(self, table: "Table") -> "PostgreSQLInsert":
        from sqlalchemy.dialects.postgresql import insert

        return insert(table)

    def classify_integrity_error(self, error: BaseException) -> IntegrityViolationKind:
        code = _read_sqlstate(_original_sql_error(error))
        if code == "23505":
            return IntegrityViolationKind.UNIQUE_CONFLICT
        if code == "23503":
            return IntegrityViolationKind.FOREIGN_KEY
        if code == "23514":
            return IntegrityViolationKind.CHECK
        return IntegrityViolationKind.UNKNOWN


class MySQLDialect(SQLiteDialect):
    def set_json_member(self, column: "ColumnElement", key: str, value: JsonValue) -> "ColumnElement":
        from sqlalchemy import func

        path = "$." + canonical_json_bytes(key).decode("utf-8")
        return func.json_set(column, path, func.json_extract(canonical_json_bytes(value).decode("utf-8"), "$"))

    @property
    def name(self) -> str:
        return "mysql"

    @property
    def prefer_update_executemany(self) -> bool:
        # Row-wise driver execution preserves each value's max_allowed_packet boundary.
        return True

    async def begin_consistent_read(self, session: "AsyncSession") -> None:
        from sqlalchemy import text

        if session.get_bind().dialect.skip_autocommit_rollback:
            # Explicit transactions still need rollback when a borrowed engine
            # suppresses it in autocommit mode. The connection option disables
            # autocommit for this scope and restores it when the session closes.
            await super().begin_consistent_read(session)
            return
        await session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
        await session.execute(text("START TRANSACTION"))

    def _database_now_expression(self) -> "ColumnElement[datetime]":
        from sqlalchemy import func

        return func.utc_timestamp(6)

    async def insert_ignore_conflict(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        index_elements: "Sequence[str]",
        conflict_columns: "Sequence[str]" = (),
    ) -> InsertResult:
        from sqlalchemy import select
        from sqlalchemy.dialects.mysql import insert
        from sqlalchemy.exc import IntegrityError

        try:
            result = await session.execute(insert(table).values(dict(values)))
        except IntegrityError as error:
            if (
                self.classify_integrity_error(error)
                is not IntegrityViolationKind.UNIQUE_CONFLICT
            ):
                raise
            predicates = [
                table.c[column] == values[column]
                for column in index_elements
            ]
            if conflict_columns:
                existing = (await session.execute(
                    select(*(table.c[column] for column in conflict_columns)).where(*predicates).limit(1)
                )).mappings().first()
                if existing is None:
                    raise
                return InsertResult(False, None, dict(existing))
            existing = await session.scalar(
                select(table.c.id).where(*predicates).limit(1)
            )
            if existing is None:
                raise
            return InsertResult(False, None)
        return InsertResult(True, int(result.inserted_primary_key[0]))

    async def insert_ignore_conflict_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        index_elements: "Sequence[str]",
    ) -> int | None:
        if not rows:
            return None
        from sqlalchemy.dialects.mysql import insert
        from sqlalchemy.exc import IntegrityError

        statement = insert(table)
        parameters = [dict(row) for row in rows]
        # Let the driver batch escaped values within its statement-size limit.
        try:
            await session.execute(statement, parameters)
        except IntegrityError as error:
            if _read_mysql_errno(error.orig) != 1062:
                raise
            # Earlier driver batches can remain pending; the idempotent retry
            # covers every row in the same outer transaction.
        else:
            return len(rows)
        column = index_elements[0]
        await session.execute(
            statement.on_duplicate_key_update(**{column: statement.inserted[column]}),
            parameters,
        )
        # FOUND_ROWS makes an ignored duplicate indistinguishable from an insert.
        return None

    async def insert_ignore_conflict_many_returning(
        self, session: "AsyncSession", *, table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]", index_elements: "Sequence[str]",
        returning: "Sequence[str]",
    ) -> "Sequence[Mapping[str, SqlValue]] | None":
        return None

    async def insert_immutable_many(
        self, session: "AsyncSession", *, table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]", index_elements: "Sequence[str]",
        conflict_column: str,
    ) -> None:
        if not rows:
            return
        from sqlalchemy import case, literal_column
        from sqlalchemy.dialects.mysql import insert

        statement = insert(table)
        current = table.c[conflict_column]
        matches = self._immutable_match(table, statement.inserted, tuple(rows[0]))
        # SQLAlchemy's MySQL drivers enable FOUND_ROWS: insert/exact no-op = 1,
        # changed duplicate = 2. A mismatch complements a bounded integer marker,
        # even without STRICT sql_mode. The caller must poison and roll back
        # the enclosing transaction when any row fails this exact comparison.
        # Keep constants out of the UPDATE parameter suffix so MySQL drivers
        # can batch the VALUES tuples within their escaped-packet limit.
        # Keep distinct surrogate IDs distinct and avoid signed BIGINT overflow.
        zero, one = literal_column("0"), literal_column("1")
        changed = case((current >= zero, -current - one), else_=-(current + one))
        statement = statement.on_duplicate_key_update(**{
            conflict_column: case((matches, current), else_=changed),
        })
        result = await session.execute(statement, [dict(row) for row in rows])
        if result.rowcount != len(rows):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "immutable_upsert_row_count_mismatch"},
            )

    async def upsert(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        set_values: "Mapping[str, SqlValue]",
        index_elements: "Sequence[str]",
    ) -> None:
        from sqlalchemy.dialects.mysql import insert

        statement = (
            insert(table)
            .values(dict(values))
            .on_duplicate_key_update(**dict(set_values))
        )
        await session.execute(statement)

    async def upsert_increment(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        values: "Mapping[str, SqlValue]",
        column: str,
        index_elements: "Sequence[str]",
        step: int = 1,
        identity_columns: "Sequence[str]" = (),
    ) -> int:
        from sqlalchemy import case, func, select, true
        from sqlalchemy.dialects.mysql import insert

        value_column = table.c[column]
        insert_values = dict(values)
        insert_values[column] = step
        insert_statement = insert(table).values({
            **{name: sql_audit_now() for name in ("updated_at", "created_at") if name in table.c},
            **insert_values,
        })
        matches = (self._immutable_match(table, insert_statement.inserted, identity_columns)
                   if identity_columns else true())
        increment = value_column + step
        set_values = {column: (case((matches, increment), else_=value_column)
                               if identity_columns else func.last_insert_id(increment))}
        if "updated_at" in table.c:
            set_values["updated_at"] = (case((matches, sql_audit_now()), else_=table.c.updated_at)
                                        if identity_columns else sql_audit_now())
        statement = (
            insert_statement.on_duplicate_key_update(**set_values)
        )
        result = await session.execute(statement)
        if not identity_columns:
            if result.rowcount == 1:
                return step
            if result.lastrowid:
                return int(result.lastrowid)
        predicates = [table.c[name] == values[name]
                      for name in (*index_elements, *identity_columns)]
        value = await session.scalar(select(value_column).where(*predicates))
        if value is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "immutable_upsert_value_missing"},
            )
        return int(value)

    async def upsert_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        set_columns: "Sequence[str]",
        index_elements: "Sequence[str]",
    ) -> None:
        if not rows:
            return
        from sqlalchemy.dialects.mysql import insert

        statement = insert(table)
        await session.execute(
            statement.on_duplicate_key_update(
                **{column: statement.inserted[column] for column in set_columns}
            ),
            [dict(row) for row in rows],
        )

    async def upsert_increment_many(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        rows: "Sequence[Mapping[str, SqlValue]]",
        column: str,
        index_elements: "Sequence[str]",
        returning_key: str,
        identity_columns: "Sequence[str]" = (),
    ) -> "Mapping[SqlValue, int]":
        if not rows:
            return {}
        from sqlalchemy import and_, case, or_, select, true
        from sqlalchemy.dialects.mysql import insert

        insert_statement = insert(table)
        value_column = table.c[column]
        matches = (self._immutable_match(table, insert_statement.inserted, identity_columns)
                   if identity_columns else true())
        increment = value_column + insert_statement.inserted[column]
        set_values = {column: (case((matches, increment), else_=value_column)
                               if identity_columns else increment)}
        if "updated_at" in table.c:
            set_values["updated_at"] = (case((matches, sql_audit_now()), else_=table.c.updated_at)
                                        if identity_columns else sql_audit_now())
        await session.execute(
            insert_statement.on_duplicate_key_update(**set_values),
            [dict(row) for row in rows],
        )
        predicates = tuple(
            and_(
                *(
                    table.c[index_element] == row[index_element]
                    for index_element in (*index_elements, *identity_columns)
                )
            )
            for row in rows
        )
        result = await session.execute(
            select(table.c[returning_key], value_column).where(or_(*predicates))
        )
        _logger.debug(
            "SQL batch executed: backend=%s operation=reserve_sequences "
            "batch_size=%s statement_count=2",
            self.name,
            len(rows),
        )
        values = {row[0]: int(row[1]) for row in result.all()}
        if identity_columns and set(values) != {row[returning_key] for row in rows}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "immutable_batch_upsert_return_keys_mismatch"},
            )
        return values

    async def delete_returning(
        self,
        session: "AsyncSession",
        *,
        table: "Table",
        where: "ColumnElement[bool]",
        returning: "Sequence[str]",
    ) -> "tuple[RowMapping, ...]":
        from sqlalchemy import and_, delete, or_, select

        primary_columns = tuple(table.primary_key.columns)
        if not primary_columns:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql_storage", "reason": "table_primary_key_missing"},
            )
        return_columns = tuple(table.c[column] for column in returning)
        selected = tuple(
            (
                await session.execute(
                    select(*primary_columns, *return_columns).where(where)
                )
            )
            .mappings()
            .all()
        )
        if not selected:
            return ()

        deleted_count = 0
        for offset in range(0, len(selected), _SQL_DELETE_RETURNING_BATCH_LIMIT):
            batch = selected[offset : offset + _SQL_DELETE_RETURNING_BATCH_LIMIT]
            predicates = []
            for row in batch:
                values = []
                for column in (*primary_columns, *return_columns):
                    value = row[column.key]
                    values.append(
                        column.is_(None) if value is None else column == value
                    )
                predicates.append(and_(*values))
            result = await session.execute(
                delete(table).where(and_(where, or_(*predicates)))
            )
            deleted_count += result.rowcount
        if deleted_count != len(selected):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        return tuple({column: row[column] for column in returning} for row in selected)

    def classify_integrity_error(self, error: BaseException) -> IntegrityViolationKind:
        code = _read_mysql_errno(_original_sql_error(error))
        if code == 1062:
            return IntegrityViolationKind.UNIQUE_CONFLICT
        if code in (1215, 1216, 1217, 1451, 1452):
            return IntegrityViolationKind.FOREIGN_KEY
        if code == 3819:
            return IntegrityViolationKind.CHECK
        return IntegrityViolationKind.UNKNOWN

    def classify_transaction_error(
        self,
        error: BaseException,
        *,
        phase: SqlTransactionPhase,
        connection_invalidated: bool,
    ) -> SqlTransactionDisposition:
        return _classify_transaction_error(error, phase, connection_invalidated)


def dialect_for_name(name: str) -> SqlAlchemyDialect:
    if name == "sqlite":
        return SQLiteDialect()
    if name == "mysql":
        return MySQLDialect()
    if name == "postgresql":
        return PostgreSQLDialect()
    raise ValueError(f"unsupported SQLAlchemy dialect: {name}")


def resolve_dialect(session: "AsyncSession") -> SqlAlchemyDialect:
    bind = session.get_bind()
    return dialect_for_name(bind.dialect.name)


def sql_integer_id() -> "BigInteger":
    from sqlalchemy import BigInteger, Integer

    return BigInteger().with_variant(Integer, "sqlite")


def sql_id_column(
    comment: str = "Surrogate row identifier used only by the SQL backend.",
) -> "Column":
    from sqlalchemy import Column

    return Column(
        "id",
        sql_integer_id(),
        primary_key=True,
        autoincrement=True,
        comment=comment,
    )


def sql_text_key(length: int = 256) -> "String":
    from sqlalchemy import String
    from sqlalchemy.dialects import mysql

    return String(length).with_variant(
        mysql.VARCHAR(length, charset="utf8mb4", collation="utf8mb4_bin"),
        "mysql",
    )


def sql_sha256() -> "CHAR":
    from sqlalchemy import CHAR
    from sqlalchemy.dialects import mysql

    return CHAR(64).with_variant(
        mysql.CHAR(64, charset="utf8mb4", collation="utf8mb4_bin"), "mysql"
    )


def sql_digest() -> "CHAR":
    """Return the canonical SQL SHA-256 type."""
    return sql_sha256()


def sql_state() -> "String":
    from sqlalchemy import String
    from sqlalchemy.dialects import mysql

    return String(64).with_variant(
        mysql.VARCHAR(64, charset="utf8mb4", collation="utf8mb4_bin"),
        "mysql",
    )


def sql_sort_key() -> "String":
    from sqlalchemy import Text
    from sqlalchemy.dialects import mysql

    return (
        Text()
        .with_variant(Text(collation="BINARY"), "sqlite")
        .with_variant(Text(collation="C"), "postgresql")
        .with_variant(
            mysql.LONGTEXT(charset="utf8mb4", collation="utf8mb4_bin"),
            "mysql",
        )
    )


def sql_binary_key(length: int) -> "LargeBinary":
    from sqlalchemy import LargeBinary
    from sqlalchemy.dialects.mysql import VARBINARY

    return LargeBinary(length).with_variant(VARBINARY(length), "mysql")


@lru_cache(maxsize=1)
def sql_epoch_seconds() -> "ColumnElement[int]":
    """Return the database statement clock for a lease predicate or write."""
    from sqlalchemy import BigInteger
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.sql.functions import FunctionElement

    class EpochSeconds(FunctionElement[int]):
        type = BigInteger()
        inherit_cache = True

    @compiles(EpochSeconds, "sqlite")
    def compile_sqlite(element: object, compiler: object, **kwargs: object) -> str:
        return "CAST(strftime('%s', 'now') AS BIGINT)"

    @compiles(EpochSeconds, "mysql")
    def compile_mysql(element: object, compiler: object, **kwargs: object) -> str:
        return "UNIX_TIMESTAMP()"

    @compiles(EpochSeconds, "postgresql")
    def compile_postgresql(element: object, compiler: object, **kwargs: object) -> str:
        return "CAST(floor(EXTRACT(epoch FROM statement_timestamp())) AS BIGINT)"

    return EpochSeconds()


def sql_blob() -> "LargeBinary":
    from sqlalchemy import LargeBinary
    from sqlalchemy.dialects import mysql

    return LargeBinary().with_variant(mysql.LONGBLOB(), "mysql")


def sql_table_options() -> "Mapping[str, str]":
    return {
        "mysql_engine": "InnoDB",
        "mysql_charset": "utf8mb4",
        "mysql_collate": "utf8mb4_bin",
        "mysql_row_format": "DYNAMIC",
    }


@lru_cache(maxsize=1)
def sql_audit_now() -> "ColumnElement[datetime]":
    """Database-clock audit time, independent of the MySQL session timezone."""
    from sqlalchemy import DateTime
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.sql.functions import FunctionElement

    class AuditNow(FunctionElement):
        type = DateTime(timezone=True)
        inherit_cache = True

    @compiles(AuditNow)
    def compile_audit_now(element: object, compiler: object, **kwargs: object) -> str:
        return "CURRENT_TIMESTAMP"

    @compiles(AuditNow, "mysql")
    def compile_mysql_audit_now(element: object, compiler: object, **kwargs: object) -> str:
        return "UTC_TIMESTAMP(6)"

    return AuditNow()


def sql_audit_columns() -> "tuple[Column, Column]":
    from sqlalchemy import Column, DateTime, DefaultClause
    from sqlalchemy.dialects import mysql
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.sql.elements import ClauseElement

    class AuditCurrentTimestamp(ClauseElement):
        inherit_cache = True

        def __str__(self) -> str:
            return "CURRENT_TIMESTAMP"

    class AuditCreatedTimestamp(ClauseElement):
        inherit_cache = True

    @compiles(AuditCurrentTimestamp)
    def compile_audit_timestamp(
        element: object, compiler: object, **kwargs: object
    ) -> str:
        return "CURRENT_TIMESTAMP"

    @compiles(AuditCurrentTimestamp, "mysql")
    def compile_mysql_audit_timestamp(
        element: object, compiler: object, **kwargs: object
    ) -> str:
        return "CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"

    @compiles(AuditCreatedTimestamp)
    def compile_created_timestamp(
        element: object, compiler: object, **kwargs: object
    ) -> str:
        return "CURRENT_TIMESTAMP"

    @compiles(AuditCreatedTimestamp, "mysql")
    def compile_mysql_created_timestamp(
        element: object, compiler: object, **kwargs: object
    ) -> str:
        return "CURRENT_TIMESTAMP"

    timestamp_type = DateTime(timezone=True).with_variant(mysql.DATETIME(), "mysql")
    return (
        Column(
            "updated_at",
            timestamp_type,
            nullable=False,
            default=sql_audit_now(),
            server_default=DefaultClause(AuditCurrentTimestamp()),
            comment="Update timestamp",
        ),
        Column(
            "created_at",
            timestamp_type,
            nullable=False,
            default=sql_audit_now(),
            server_default=DefaultClause(AuditCreatedTimestamp()),
            comment="Creation timestamp",
        ),
    )


def sql_audit_indexes(table: "Table") -> "tuple[Index, Index]":
    """Return the required timestamp query indexes for a physical table."""
    return (
        sql_query_index(table, "updated_at"),
        sql_query_index(table, "created_at"),
    )


def sql_unique(table: "Table", *columns: str) -> None:
    from sqlalchemy import Index, UniqueConstraint

    _validate_index_columns(columns)
    constraint = UniqueConstraint(*(table.c[column] for column in columns))
    constraint.info["ddl_dialect"] = "portable"
    constraint.ddl_if(dialect=("sqlite", "postgresql"))
    table.append_constraint(constraint)
    index = Index(
        f"uk_{'_'.join(columns)}",
        *(table.c[column] for column in columns),
        unique=True,
    )
    index.info["ddl_dialect"] = "mysql"
    index.ddl_if(dialect="mysql")


def sql_query_index(
    table: "Table", *columns: str, mysql_length: int | None = None
) -> "Index":
    from sqlalchemy import Index, String
    from sqlalchemy.schema import conv

    _validate_index_columns(columns)
    column_objects = tuple(table.c[column] for column in columns)
    portable = Index(
        conv(f"ix_{table.name}_{'_'.join(columns)}"),
        *column_objects,
    )
    portable.info["ddl_dialect"] = "portable"
    portable.ddl_if(dialect=("sqlite", "postgresql"))
    mysql_prefixes = {
        column.name: 128 for column in column_objects
        if isinstance(column.type, String)
        and (column.type.length is None or column.type.length > 128)
    }
    if mysql_length is not None:
        mysql_prefixes[columns[-1]] = mysql_length
    mysql_options: dict[str, object] = {}
    if mysql_prefixes:
        mysql_options["mysql_length"] = mysql_prefixes
    mysql = Index(
        f"ix_{'_'.join(columns)}",
        *column_objects,
        **mysql_options,
    )
    mysql.info["ddl_dialect"] = "mysql"
    mysql.ddl_if(dialect="mysql")
    return portable


def _validate_index_columns(columns: tuple[str, ...]) -> None:
    if not columns or len(columns) > 3:
        raise ValueError("SQL composite indexes must contain one to three columns")


async def configure_sqlite_engine(engine: "AsyncEngine") -> None:
    if engine.dialect.name != "sqlite":
        raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
    from sqlalchemy import event

    sync_engine = engine.sync_engine
    if not event.contains(sync_engine, "checkout", configure_sqlite_connection):
        event.listen(sync_engine, "checkout", configure_sqlite_connection)
        _logger.debug("SQLite checkout PRAGMA listener registered")


def configure_sqlite_connection(
    dbapi_connection: _SqliteConnection,
    _connection_record: _SqliteEventValue,
    _connection_proxy: _SqliteEventValue,
) -> None:
    from sqlalchemy.engine import AdaptedConnection

    if isinstance(dbapi_connection, AdaptedConnection):
        try:
            dbapi_connection.run_async(_configure_async_sqlite_connection)
        except ValueError as error:
            if error.args == ("no active connection",):
                from sqlite3 import OperationalError

                raise OperationalError("no active connection") from error
            raise
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
    finally:
        cursor.close()


async def _configure_async_sqlite_connection(connection: "aiosqlite.Connection") -> None:
    # Create the cursor with the first statement and reuse it for the second;
    # the buffered adapter adds worker round trips per cursor and result set.
    async with connection.execute("PRAGMA foreign_keys=ON") as cursor:
        await cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")


def column_type_matches(
    connection: "Connection",
    *,
    expected: "Column",
    actual: "Mapping[str, object]",
) -> bool:
    """Return whether an expected column type is compatible with the reflected one."""
    from sqlalchemy import JSON, LargeBinary

    expected_type = expected.type.dialect_impl(connection.dialect)
    actual_type = actual.get("type")
    dialect_name = connection.dialect.name
    if dialect_name == "mysql" and expected.name == "lease_expires_at":
        from sqlalchemy.dialects.mysql import DATETIME

        if isinstance(expected_type, DATETIME) and (
            not isinstance(actual_type, DATETIME)
            or (actual_type.fsp or 0) != (expected_type.fsp or 0)
        ):
            return False
    if _type_family(expected_type) != _type_family(
        actual_type
    ) and not _boolean_compatible(dialect_name, expected_type, actual_type):
        return False
    if isinstance(expected_type, LargeBinary) and not _binary_compatible(
        dialect_name, expected_type, actual_type
    ):
        return False
    if isinstance(expected_type, JSON) and not _json_compatible(
        expected_type, actual_type
    ):
        return False
    return not (
        _type_family(expected_type) == "integer"
        and not _integer_compatible(dialect_name, expected_type, actual_type)
    )


def _type_family(value: object) -> str:
    from sqlalchemy import JSON, Boolean, DateTime, LargeBinary, Text

    name = type(value).__name__.lower() if value is not None else ""
    rendered = str(value).lower()
    if isinstance(value, (DateTime,)) or "datetime" in name or "timestamp" in rendered:
        return "datetime"
    if isinstance(value, (JSON,)) or name == "json" or "json" in rendered:
        return "json"
    if isinstance(value, (Boolean,)) or name == "boolean" or "bool" in rendered:
        return "boolean"
    if isinstance(value, (LargeBinary,)) or "binary" in name or "blob" in rendered:
        return "binary"
    if (
        isinstance(value, Text)
        or "char" in rendered
        or "text" in rendered
        or "clob" in rendered
    ):
        return "text"
    if (
        "int" in name
        or "int" in rendered
        or "numeric" in rendered
        or "decimal" in rendered
    ):
        return "integer"
    if "float" in name or "real" in rendered:
        return "float"
    return name or rendered


def _type_name(value: object) -> str:
    return str(value).replace(" ", "").lower()


def _boolean_compatible(dialect_name: str, expected: object, actual: object) -> bool:
    from sqlalchemy import Boolean

    if not isinstance(expected, Boolean):
        return False
    rendered = _type_name(actual)
    if dialect_name == "mysql":
        if rendered in {"boolean", "bool"}:
            return True
        if rendered.startswith("tinyint"):
            from sqlalchemy.dialects.mysql import TINYINT

            width = actual.display_width if isinstance(actual, TINYINT) else None
            return width == 1 or rendered == "tinyint(1)"
    return type(actual).__name__.lower() in {"boolean", "bool"} or rendered in {
        "boolean",
        "bool",
    }


def _binary_compatible(dialect_name: str, expected: object, actual: object) -> bool:
    rendered = _type_name(actual)
    if dialect_name == "mysql":
        from sqlalchemy.dialects.mysql import BLOB

        expected_name = "blob" if type(expected) is BLOB else "longblob"
        return rendered == expected_name or type(actual).__name__.lower() == expected_name
    if dialect_name == "postgresql":
        return rendered == "bytea" or type(actual).__name__.lower() == "bytea"
    return rendered in {"blob", "largebinary"} or type(actual).__name__.lower() in {
        "blob",
        "largebinary",
    }


def _json_compatible(expected: object, actual: object) -> bool:
    expected_name = type(expected).__name__.lower()
    actual_name = type(actual).__name__.lower()
    rendered = _type_name(actual)
    if expected_name == "jsonb":
        return actual_name == "jsonb" or rendered == "jsonb"
    return (actual_name == "json" or rendered == "json") and "jsonb" not in rendered


def _integer_compatible(dialect_name: str, expected: object, actual: object) -> bool:
    if _type_family(actual) != "integer":
        return False
    if dialect_name == "sqlite":
        return True
    expected_name = _type_name(expected)
    actual_name = _type_name(actual)
    if "bigint" in expected_name:
        return "bigint" in actual_name
    if "smallint" in expected_name:
        return any(
            name in actual_name for name in ("smallint", "integer", "int", "bigint")
        )
    return any(name in actual_name for name in ("integer", "int", "bigint"))


def classify_integrity_error_by_message(
    error: BaseException,
    *,
    unique_markers: "Sequence[str]",
    foreign_key_markers: "Sequence[str]" = ("foreign key",),
    check_markers: "Sequence[str]" = ("check constraint",),
) -> IntegrityViolationKind:
    message = str(error).lower()
    if any(marker.lower() in message for marker in unique_markers):
        return IntegrityViolationKind.UNIQUE_CONFLICT
    if any(marker.lower() in message for marker in foreign_key_markers):
        return IntegrityViolationKind.FOREIGN_KEY
    if any(marker.lower() in message for marker in check_markers):
        return IntegrityViolationKind.CHECK
    return IntegrityViolationKind.UNKNOWN


def classify_sql_error(error: BaseException) -> SqlErrorKind:
    from sqlalchemy.exc import DBAPIError, IntegrityError

    if isinstance(error, IntegrityError):
        return SqlErrorKind.INTEGRITY
    if not isinstance(error, DBAPIError):
        return SqlErrorKind.UNKNOWN
    original = error.orig
    if _is_sqlite_busy(original):
        return SqlErrorKind.RETRYABLE_TRANSACTION
    if _read_sqlstate(original) in {"40001", "40P01"}:
        return SqlErrorKind.RETRYABLE_TRANSACTION
    if _read_mysql_errno(original) in {1205, 1213}:
        return SqlErrorKind.RETRYABLE_TRANSACTION
    return SqlErrorKind.DATABASE


def is_retryable_sql_transaction(error: BaseException) -> bool:
    return classify_sql_error(error) is SqlErrorKind.RETRYABLE_TRANSACTION


def _classify_transaction_error(
    error: BaseException,
    phase: SqlTransactionPhase,
    connection_invalidated: bool,
) -> SqlTransactionDisposition:
    from sqlalchemy.exc import IntegrityError

    if isinstance(error, AIError):
        return SqlTransactionDisposition.NONRETRYABLE_ABORTED
    if isinstance(error, IntegrityError):
        return SqlTransactionDisposition.NONRETRYABLE_ABORTED
    if classify_sql_error(error) is SqlErrorKind.RETRYABLE_TRANSACTION:
        if phase is SqlTransactionPhase.BODY:
            return SqlTransactionDisposition.RETRYABLE_ABORTED
        if not connection_invalidated:
            return SqlTransactionDisposition.RETRYABLE_ABORTED
        return SqlTransactionDisposition.COMMIT_UNKNOWN
    if phase is SqlTransactionPhase.COMMIT:
        return SqlTransactionDisposition.COMMIT_UNKNOWN
    return SqlTransactionDisposition.NONRETRYABLE_ABORTED


def _is_sqlite_busy(error: BaseException) -> bool:
    try:
        code = error.sqlite_errorcode
    except AttributeError:
        code = None
    if isinstance(code, int) and (code & 0xFF) == 5:
        return True
    try:
        name = error.sqlite_errorname
    except AttributeError:
        return False
    return isinstance(name, str) and name.upper().startswith("SQLITE_BUSY")


def _read_sqlstate(error: BaseException) -> "str | None":
    try:
        value = error.sqlstate
    except AttributeError:
        pass
    else:
        if value is not None:
            return str(value).upper()
    try:
        value = error.pgcode
    except AttributeError:
        pass
    else:
        if value is not None:
            return str(value).upper()
    return None


def _read_mysql_errno(error: BaseException) -> "int | None":
    try:
        value = error.errno
    except AttributeError:
        value = None
    if value is None:
        value = error.args[0] if error.args else None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _original_sql_error(error: BaseException) -> BaseException:
    from sqlalchemy.exc import DBAPIError

    return error.orig if isinstance(error, DBAPIError) else error


__all__ = [
    "InsertResult",
    "IntegrityViolationKind",
    "MySQLDialect",
    "PostgreSQLDialect",
    "SQLiteDialect",
    "SqlAlchemyDialect",
    "SqlErrorKind",
    "SqlTransactionDisposition",
    "SqlTransactionPhase",
    "SqlValue",
    "classify_integrity_error_by_message",
    "classify_sql_error",
    "column_type_matches",
    "configure_sqlite_engine",
    "dialect_for_name",
    "is_retryable_sql_transaction",
    "resolve_dialect",
    "sql_audit_columns",
    "sql_audit_now",
    "sql_audit_indexes",
    "sql_binary_key",
    "sql_blob",
    "sql_digest",
    "sql_epoch_seconds",
    "sql_id_column",
    "sql_integer_id",
    "sql_query_index",
    "sql_sha256",
    "sql_sort_key",
    "sql_state",
    "sql_table_options",
    "sql_text_key",
    "sql_unique",
]
