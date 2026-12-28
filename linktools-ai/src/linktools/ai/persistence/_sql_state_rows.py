#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SQL state row encoding, decoding, query and locator primitives."""

import hashlib
from collections.abc import Mapping, Sequence
from datetime import timezone
from typing import TYPE_CHECKING

from ..errors import AIError, ErrorCode
from ._content_reference_projection import (
    CONTENT_REFERENCE_COLUMNS,
    EXECUTION_REFERENCE_COLUMNS,
    pack_execution_references,
    tool_content_reference_values,
    unpack_execution_references,
)
from ._record_owner import (
    record_owner_names,
    record_owner_rows,
    record_owner_table,
    record_owner_values,
    record_scan_kinds,
)
from ._record_query import ExecutionRecoveryCandidateQuery, record_scan_projection
from ._state_row_fields import (
    _datetime_or_none,
    _row_bool,
    _row_mapping,
    _row_nonnegative_int,
    _row_optional_string,
    _row_string,
    _row_subject_id,
)
from ._turn_sql_schema import unoccupied_turn_route
from .state import (
    RecordQuery,
    StoredFact,
    StoredOperation,
    StoredRecord,
    validate_record_key,
    validate_store_key,
    validate_stream_key,
)

if TYPE_CHECKING:
    from sqlalchemy import MetaData, Table
    from sqlalchemy.sql import ColumnElement, CompoundSelect, FromClause, Select


_GROUP_RECORD_BIND_BUDGET = 999

def _payload_table(metadata: "MetaData") -> "Table":
    """Resolve the shared content owner without implicit schema provisioning."""
    from ._step_schema import native_message_sql_tables

    table = metadata.tables.get("ai_messages")
    return native_message_sql_tables()["ai_messages"] if table is None else table

_MYSQL_STATE_BLOB_MAX_BYTES = 65_535

def _record_values(record: StoredRecord, *, mysql_state_blob: bool = False) -> dict[str, object]:
    payload = record.payload_bytes
    if mysql_state_blob and payload is not None and len(payload) > _MYSQL_STATE_BLOB_MAX_BYTES:
        raise AIError(
            ErrorCode.STORAGE_PAYLOAD_TOO_LARGE,
            "MySQL State binary payload exceeds the BLOB capacity",
            safe_details={"phase": "state_record_write", "column": "payload_bytes",
                          "size_bytes": len(payload), "max_bytes": _MYSQL_STATE_BLOB_MAX_BYTES},
        )
    data = dict(record.data)
    if record.kind == "execution" and record_owner_table(record.key) == "ai_execution_records":
        stored_data, references = pack_execution_references(data)
    else:
        stored_data, references = data, tool_content_reference_values(record.kind, data)
    values: dict[str, object] = {
        "key": validate_record_key(record.key),
        "key_locator": _key_locator(record.key),
        "scope_locator": _key_locator(record.scope_key),
        "parent_locator": _key_locator(record.parent_key),
        "sort_prefix": record.sort_key[:128],
        "scope_key": record.scope_key,
        "parent_key": record.parent_key,
        "subject_id": None
        if record.subject_id is None
        else record.subject_id.encode("utf-8"),
        "kind": record.kind,
        "scan_kind": record_scan_projection(record.kind, record.state, record.data),
        "sort_key": record.sort_key,
        "state": record.state,
        "storage_revision": record.storage_revision,
        "lease_owner": record.lease_owner,
        "lease_fence": record.lease_fence,
        "lease_expires_at": (None if record.lease_expires_at is None
                             else record.lease_expires_at.astimezone(timezone.utc)),
        "payload_json": stored_data,
        "payload_bytes": record.payload_bytes,
    }
    values.update(references)
    return values

def _record_insert_rows(
    owner: str, records: Sequence[StoredRecord], store_key: bytes, *, dialect: str | None = None,
) -> list[dict[str, object]]:
    mysql_state_blob = dialect == "mysql" and owner == "ai_state_records"
    rows = [{**record_owner_values(owner, _record_values(record, mysql_state_blob=mysql_state_blob)),
             "store_key": store_key}
            for record in records]
    if owner == "ai_execution_records":
        for row in rows:
            unoccupied = unoccupied_turn_route(row["key_locator"])
            row.update(turn_request_route=unoccupied, turn_occupied_route=unoccupied)
    # Unset projections have the schema's NULL default on INSERT; CAS still
    # explicitly clears a previously populated slot when the payload changes.
    for column in CONTENT_REFERENCE_COLUMNS.get(owner, ()):
        if any(row.get(column) is not None for row in rows):
            for row in rows:
                row.setdefault(column, None)
        else:
            for row in rows:
                row.pop(column, None)
    return rows

def _record_from_row(row: Mapping[str, object]) -> StoredRecord:
    try:
        _row_store_key(row["store_key"])
        _validate_locators(row, "key", "scope_key", "parent_key")
        if row["sort_prefix"] != row["sort_key"][:128]:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "record_sort_prefix_mismatch"},
            )
        key = _row_record_key(row["key"])
        kind = _row_string(row["kind"])
        data = _row_mapping(row["payload_json"])
        if kind == "execution" and record_owner_table(key) == "ai_execution_records":
            data = unpack_execution_references(data, row)
        record = StoredRecord(
            key,
            row["scope_key"],
            row["parent_key"],
            kind,
            row["sort_key"],
            _row_optional_string(row["state"]),
            _row_nonnegative_int(row["storage_revision"]),
            _row_optional_string(row["lease_owner"]),
            _row_nonnegative_int(row["lease_fence"]),
            _datetime_or_none(row["lease_expires_at"]),
            data,
            subject_id=_row_subject_id(row["subject_id"]),
            payload_bytes=row["payload_bytes"],
        )
    except AIError:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "record_row_fields_invalid"},
        ) from error
    return record

def _fact_values(fact: StoredFact) -> dict[str, object]:
    return {
        "stream_key": validate_stream_key(fact.stream_key),
        "stream_locator": _key_locator(fact.stream_key),
        "owner_locator": _key_locator(fact.owner_key),
        "sequence": fact.sequence,
        "owner_key": validate_record_key(fact.owner_key),
        "kind": fact.kind,
        "subject_id": None
        if fact.subject_id is None
        else fact.subject_id.encode("utf-8"),
        "state": fact.state,
        "payload_json": dict(fact.data),
    }

def _fact_from_row(row: Mapping[str, object]) -> StoredFact:
    try:
        _row_store_key(row["store_key"])
        _validate_locators(row, "stream_key", "owner_key")
        return StoredFact(
            _row_stream_key(row["stream_key"]),
            _row_nonnegative_int(row["sequence"]),
            _row_record_key(row["owner_key"]),
            _row_string(row["kind"]),
            _row_subject_id(row["subject_id"]),
            _row_optional_string(row["state"]),
            _row_mapping(row["payload_json"]),
        )
    except AIError:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "fact_row_fields_invalid"},
        ) from error

def _operation_values(value: StoredOperation) -> dict[str, object]:
    values: dict[str, object] = {
        "operation_key": value.key,
        "operation_locator": _key_locator(value.key),
        "stream_locator": _key_locator(value.stream_key),
        "stream_key": validate_stream_key(value.stream_key),
        "sequence": value.sequence,
        "state": value.state,
        "compactable": value.compactable,
        "payload_json": dict(value.data),
    }
    return values

def _operation_from_row(row: Mapping[str, object]) -> StoredOperation:
    try:
        _row_store_key(row["store_key"])
        _validate_locators(row, "operation_key", "stream_key")
        return StoredOperation(
            row["operation_key"],
            _row_stream_key(row["stream_key"]),
            _row_nonnegative_int(row["sequence"]),
            _row_string(row["state"]),
            _row_bool(row["compactable"]),
            _row_mapping(row["payload_json"]),
        )
    except AIError:
        raise
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "operation_row_fields_invalid"},
        ) from error

def _key_locator(value: bytes | None) -> str | None:
    return None if value is None else hashlib.sha256(value).hexdigest()

def _locator_column(column: "ColumnElement") -> "ColumnElement":
    name = "key_locator" if column.name == "key" else column.name.removesuffix("_key") + "_locator"
    return column.table.c[name]

def _key_matches(column: "ColumnElement", value: bytes | None) -> "ColumnElement[bool]":
    from sqlalchemy import and_

    return and_(_locator_column(column) == _key_locator(value), column == value)

def _keys_match(column: "ColumnElement", values: Sequence[bytes]) -> "ColumnElement[bool]":
    from sqlalchemy import and_

    values = tuple(values)
    return and_(_locator_column(column).in_(tuple(_key_locator(value) for value in values)), column.in_(values))

def _validate_locators(row: Mapping[str, object], *names: str) -> None:
    for name in names:
        locator = "key_locator" if name == "key" else name.removesuffix("_key") + "_locator"
        raw = row[name]
        if raw is not None and type(raw) is not bytes:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "locator_key_not_bytes"},
            )
        if row[locator] != _key_locator(raw):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "locator_digest_mismatch"},
            )

def _sort_key_prefix_upper_bound(prefix: bytes) -> bytes | None:
    for index in range(len(prefix) - 1, -1, -1):
        value = prefix[index]
        if value < 255:
            return prefix[:index] + bytes((value + 1,))
    return None

def _row_stream_key(value: object) -> bytes:
    try:
        return validate_stream_key(value)
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "stream_key_invalid"},
        ) from error

def _row_record_key(value: object) -> bytes:
    try:
        return validate_record_key(value)
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "record_key_invalid"},
        ) from error

def _row_store_key(value: object) -> bytes:
    try:
        return validate_store_key(value)
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "sql", "reason": "store_key_invalid"},
        ) from error

def _require_scan_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("scan page limit must be positive")

def _record_query_statement(metadata: "MetaData", store_key: bytes, query: RecordQuery,
                            *, content_columns: Sequence[str] = (), dialect: str | None = None) -> "Select | CompoundSelect":
    from sqlalchemy import literal_column, select, union_all

    if query.kind is not None and query.kind.rstrip(" ") in {"execution", "task_graph"}:
        # Each disjoint range keeps all possible members of the global page.
        # Logical filters and raw-key cursors apply before each branch limit.
        columns = EXECUTION_REFERENCE_COLUMNS if query.kind.rstrip(" ") == "execution" else content_columns
        branches = [
            _record_page_statement(
                record_owner_rows(metadata, kind=query.kind, owner=owner, scan_kind=bucket,
                                  content_columns=columns),
                store_key, query,
            )
            for owner in record_owner_names(kind=query.kind)
            for bucket in (("e:1",) if isinstance(query, ExecutionRecoveryCandidateQuery)
                           else record_scan_kinds(query.kind, query.states))
        ]
        if len(branches) == 1:
            return branches[0]
        if dialect == "mysql" and isinstance(query, ExecutionRecoveryCandidateQuery) and query.limit is not None:
            # MySQL accepts ordered, bounded parenthesized UNION arms directly.
            # Avoid materializing each arm as a derived table before the global merge.
            return union_all(*branches).order_by(
                literal_column("sort_prefix"), literal_column("sort_key"), literal_column("`key`"),
            ).limit(query.limit)
        if branches:
            candidates = union_all(*(select(branch.subquery()) for branch in branches)).subquery()
            statement = select(candidates).order_by(
                candidates.c.sort_prefix, candidates.c.sort_key, candidates.c.key,
            )
            return statement.limit(query.limit) if query.limit is not None else statement
    return _record_page_statement(record_owner_rows(metadata, kind=query.kind,
                                                   content_columns=content_columns), store_key, query)

def _record_page_statement(table: "FromClause", store_key: bytes, query: RecordQuery) -> "Select":
    from sqlalchemy import and_, or_, select

    conditions = [table.c.store_key == store_key]
    if query.scope_key is not None:
        conditions.append(_key_matches(table.c.scope_key, query.scope_key))
    if query.parent_key is not None:
        conditions.append(_key_matches(table.c.parent_key, query.parent_key))
    if query.kind is not None:
        conditions.append(table.c.kind == query.kind)
    if query.states is not None:
        conditions.append(table.c.state == next(iter(query.states)) if len(query.states) == 1
                          else table.c.state.in_(tuple(query.states)))
    if query.sort_key_prefix is not None:
        conditions.append(table.c.sort_prefix >= query.sort_key_prefix[:128])
        conditions.append(table.c.sort_key >= query.sort_key_prefix)
        prefix_end = _sort_key_prefix_upper_bound(query.sort_key_prefix)
        if prefix_end is not None:
            conditions.append(table.c.sort_key < prefix_end)
    if query.after_sort_key is not None:
        conditions.append(table.c.sort_prefix >= query.after_sort_key[:128])
    if query.after_sort_key is not None and query.after_key is not None:
        conditions.append(
            or_(
                table.c.sort_key > query.after_sort_key,
                and_(
                    table.c.sort_key == query.after_sort_key,
                    table.c.key > validate_record_key(query.after_key),
                ),
            )
        )
    elif query.after_sort_key is not None:
        conditions.append(table.c.sort_key > query.after_sort_key)
    statement = (
        select(table)
        .where(*conditions)
        .order_by(
            table.c.sort_prefix,
            table.c.sort_key,
            table.c.key,
        )
    )
    if query.limit is not None:
        statement = statement.limit(query.limit)
    return statement


__all__ = ['_GROUP_RECORD_BIND_BUDGET', '_MYSQL_STATE_BLOB_MAX_BYTES', '_fact_from_row', '_fact_values', '_key_locator', '_key_matches', '_keys_match', '_locator_column', '_operation_from_row', '_operation_values', '_payload_table', '_record_from_row', '_record_insert_rows', '_record_page_statement', '_record_query_statement', '_record_values', '_require_scan_limit', '_row_record_key', '_row_store_key', '_row_stream_key', '_sort_key_prefix_upper_bound', '_validate_locators']
