#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One SQL state transaction and its server clock."""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, TypeVar

from linktools.core import environ

from ..core import validate_resource_id
from ..errors import AIError, ErrorCode
from ..storage import (
    MySQLDialect,
    PostgreSQLDialect,
    SQLiteDialect,
    SqlStorageContext,
    sql_audit_now,
)
from . import _sql_state_rows as _sql_rows
from ._archive_read import ArchiveNodeRead, ArchiveNodeSlot
from ._content_reference_projection import CONTENT_REFERENCE_COLUMNS
from ._record_owner import (
    EXECUTION_SHELL_KIND,
    record_owner_columns,
    record_owner_edge,
    record_owner_rows,
    record_owner_table,
    record_owner_values,
)
from ._run_counters import (
    RUN_COUNTER_COLUMNS,
    run_counter_address,
    run_counter_page_start,
    run_counter_streams,
)
from ._state_row_fields import _row_nonnegative_int
from ._state_sort_sql import binary_sort_key
from ._turn_sql_schema import TURN_REQUEST_MAX_BYTES
from .state import (
    STATE_GROUP_ARCHIVE_KEY,
    FactQuery,
    FactScanCursor,
    OperationQuery,
    OperationScanCursor,
    RecordLeaseTransition,
    RecordQuery,
    RecordReplacement,
    RecordScanCursor,
    StateTransactionNestingError,
    StoredFact,
    StoredOperation,
    StoredRecord,
    active_state_scope,
    is_active_state_transaction,
    record_key,
    validate_operation_replacement,
    validate_record_identity,
    validate_record_key,
    validate_record_replacement,
    validate_relation_key,
    validate_store_key,
    validate_stream_key,
)

if TYPE_CHECKING:
    from typing import Literal

    from sqlalchemy import MetaData, Table
    from sqlalchemy.engine import Result
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql import ColumnElement, CompoundSelect, Executable, Select

    from ..storage import SqlValue, TurnCoordination, TurnScopeIdentity
    from ._execution_authority import ExecutionAuthority, InitialExecutionAuthority
    from ._turn_sql import Route, SqlTurnObservation, SqlTurnProof


ValueT = TypeVar("ValueT")

_logger = environ.get_logger("ai.runtime.state.sql")

_RECORD_DELETE_BATCH_SIZE = 192

# One partition bind plus a locator and raw identity per key fits SQLite 999.
_RAW_KEY_BATCH_SIZE = 499

# Eighteen record values plus the store key fit SQLite 999 at this batch size.
_IMMUTABLE_RECORD_BATCH_SIZE = 48

# One store and two stream predicates leave 996 SQLite sequence binds.
_FACT_READ_BATCH_SIZE = 996

# Each SQLite row uses 16 CASE binds and 10 key/CAS binds, plus one
# store bind per statement: 38 * 26 + 1 = 989, within the 999 budget.
_RECORD_REPLACE_BATCH_SIZE = 38

# Store, scope, and kind predicates leave 996 SQLite subject binds.
_RECORD_SUBJECT_READ_BATCH_SIZE = 995

_ARCHIVE_READ_BIND_BUDGET = 999

# MySQL repeats fixed predicates/JSON paths across eight branches plus direct content.
_ARCHIVE_READ_FIXED_BINDS = 145

class _SqlTransactionClock:
    """Keep one database timestamp within one physical transaction."""

    def __init__(self, session: "AsyncSession", context: SqlStorageContext) -> None:
        self._session = session
        self._context = context
        self._now: datetime | None = None

    def observe(self, timestamp: datetime) -> None:
        if self._now is None:
            self._now = timestamp

    async def now(self) -> datetime:
        if self._now is None:
            self._now = await self._context.run_statement(
                self._context.dialect.database_now(self._session)
            )
        return self._now

class _SqlTransaction:
    def __init__(
        self,
        session: "AsyncSession",
        metadata: "MetaData",
        context: SqlStorageContext,
        store_key: bytes,
        *,
        clock: _SqlTransactionClock | None = None,
        observers: list[Callable[[bool], None]] | None = None,
        native_content_index: bool = False,
    ) -> None:
        validate_store_key(store_key)
        self._session = session
        self._metadata = metadata
        self._context = context
        self._store_key = store_key
        self._guarded_record_revisions: dict[bytes, int] = {}
        self._payloads_published = False
        self._deleted_records = False
        self._record_cache: dict[bytes, StoredRecord | None] = {}
        self._sequence_cache: dict[bytes, int] = {}
        self._clock = clock if clock is not None else _SqlTransactionClock(session, context)
        self._mutation_error: BaseException | None = None
        self._observers = observers
        self._native_content_index = native_content_index

    def cached_records(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredRecord | None]:
        if not is_active_state_transaction(self):
            raise StateTransactionNestingError("record cache requires its active storage transaction")
        return {key: self._record_cache[key] for key in keys if key in self._record_cache}

    async def read_sql_rows(
        self, context: SqlStorageContext, statement: "Select",
    ) -> tuple[Mapping[str, object], ...]:
        from sqlalchemy.sql import Select, visitors
        from sqlalchemy.sql.dml import UpdateBase
        from sqlalchemy.sql.elements import TextClause
        from sqlalchemy.sql.selectable import ForUpdateArg

        if (not isinstance(statement, Select) or context.engine is not self._context.engine
                or context.closed or self._context.closed or not is_active_state_transaction(self)
                or any(isinstance(node, (UpdateBase, TextClause, ForUpdateArg))
                       for node in visitors.iterate(statement))):
            raise StateTransactionNestingError("native rows require a read-only SQL plan in their active boundary")
        return tuple(dict(row) for row in (await self._execute(statement)).mappings())

    async def _claim_execution_owned_standalone(
        self, scope: "TurnScopeIdentity", *, execution_id: str, request_key: str,
        request_digest: str, owner_id: str, token: str, duration: float,
        publish: "Callable[[InitialExecutionAuthority], Awaitable[int]] | None" = None,
    ) -> "TurnCoordination | None":
        """Claim an explicitly converted standalone scope; never inspect old receipts."""
        from datetime import timedelta

        from sqlalchemy import and_, insert, select, true

        from ._execution_authority import ExecutionAuthority, InitialExecutionAuthority
        from ._turn_sql import (
            STANDALONE,
            SqlTurnNotOwned,
            SqlTurnProof,
            SqlTurnRows,
            turn_hex,
        )

        active = active_state_scope()
        if active is None or not active.writable or not is_active_state_transaction(self):
            raise StateTransactionNestingError("standalone authority claim requires its SQL write boundary")
        source = SqlTurnRows(self._metadata, self._store_key, scope, coowned=True)
        dialect = self._context.dialect
        clock = dialect.read_snapshot_time_expression()
        for value, width in ((owner_id, 32), (token, 32), (request_digest, 64)):
            turn_hex(value, width)
        request = source.select_standalone_execution_receipt(
            route="request", identity=request_key, clock=clock,
        ).subquery()
        table = self._table("ai_execution_records")
        key = source.execution_key(execution_id)
        seed = select(clock.label("claim_clock")).subquery()
        row = (await self._execute(select(
            seed.c.claim_clock, request, table.c.id.label("candidate_id"),
            table.c.turn_revision.label("candidate_revision"), table.c.kind.label("candidate_kind"),
        ).select_from(seed.outerjoin(request, true()).outerjoin(table, and_(
            table.c.store_key == self._store_key, table.c.key_locator == hashlib.sha256(key).hexdigest(),
            table.c.key == key,
        ))))).mappings().one()
        fence, revision = 1, row["candidate_revision"]
        session_key = f"request:{request_key}"
        same_retained_execution = False
        try:
            if row["key"] is not None:
                if row["turn_slot_kind"] != STANDALONE:
                    raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                previous, current = source.parse_standalone_control_receipt(row, decode_time=dialect.decode_database_time)
                if previous.request_digest != request_digest:
                    raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                if current is not None and not current.expired:
                    return previous.coordination(scope)
                if previous.owner_id == owner_id:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                prior_revision = row["turn_revision"]
                if current is not None:
                    old_token = row["turn_token"].decode("ascii")
                    locked = await self._execute(source.control_guard(
                        session_key=session_key, execution_id=previous.execution_id, token=old_token,
                        fence=previous.fence, revision=prior_revision,
                    ))
                    if locked.rowcount != 1:
                        raise SqlTurnNotOwned()
                    parked = await self._execute(source.park_standalone_control(
                        previous, token=old_token, revision=prior_revision + 1, receipt=token,
                        kind="expire", clock=clock, sqlite=dialect.single_writer,
                    ))
                    if parked.rowcount != 1:
                        raise SqlTurnNotOwned()
                    previous = replace(previous, active=False, receipt_id=token, receipt_kind="expire")
                    prior_revision += 2
                fence = previous.fence + 1
                if previous.execution_id != execution_id:
                    archived = await self._execute(source.archive_parked_standalone_control(
                        previous, revision=prior_revision,
                    ))
                    if archived.rowcount != 1:
                        raise SqlTurnNotOwned()
                else:
                    same_retained_execution = True
                    revision = prior_revision
            if not 1 <= fence <= 2**63 - 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "standalone_claim_fence_out_of_range"},
                )
            proof = SqlTurnProof(execution_id, session_key, request_key, request_digest, owner_id,
                                 fence, False, token, "claim", True)
            # This expiry is provisional until the exact unique write returns.
            expires_at = dialect.decode_database_time(row["claim_clock"]) + timedelta(seconds=duration)
            if revision is None:
                authority = ExecutionAuthority(scope, execution_id, session_key, token, fence)
                if publish is not None:
                    receipt = source.standalone_control_claim_values(proof, expiry=expires_at)
                    insertion = InitialExecutionAuthority(authority, timedelta(seconds=duration), receipt_values={
                        "turn_request_route": receipt["turn_request_route"],
                        "turn_receipt": receipt["turn_receipt"],
                    })
                    control_id = await publish(insertion)
                    if type(control_id) is not int or insertion.control_id != control_id:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    return proof.coordination(scope, token=token)
                values = authority.shell_values(store_key=self._store_key, expiry=expires_at)
                values.update(source.standalone_control_claim_values(proof, expiry=expires_at))
                reserved = await self._execute(insert(table).values(values))
                self._record_cache[key] = None
            else:
                if publish is not None:
                    if not same_retained_execution:
                        raise AIError(ErrorCode.STORAGE_CONFLICT)
                    if row["candidate_kind"] != EXECUTION_SHELL_KIND:
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"phase": "native_execution_receipt", "reason": "retained_candidate_is_not_execution_shell"},
                        )
                    authority = ExecutionAuthority(scope, execution_id, session_key, token, fence)
                    values = source.standalone_control_claim_values(proof, expiry=expires_at)
                    insertion = InitialExecutionAuthority(authority, timedelta(seconds=duration), receipt_values={
                        "turn_request_route": values["turn_request_route"],
                        "turn_receipt": values["turn_receipt"],
                    }, shell_revision=(row["candidate_id"], revision))
                    control_id = await publish(insertion)
                    if type(control_id) is not int or control_id != row["candidate_id"] or insertion.control_id != control_id:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    return proof.coordination(scope, token=token)
                reserved = await self._execute(source.claim_standalone_control(
                    proof, expiry=expires_at, previous_revision=revision,
                ))
            if reserved.rowcount != 1:
                raise SqlTurnNotOwned()
            now = await self._context.run_statement(dialect.database_current_time(self._session))
            granted = await self._execute(source.control_set_expiry(
                execution_id=execution_id, token=token, fence=fence,
                expiry=now + timedelta(seconds=duration),
            ))
            if granted.rowcount != 1:
                raise SqlTurnNotOwned()
        except BaseException as error:
            self._abort_mutation(error)
            raise
        return proof.coordination(scope, token=token)

    async def _regrant_native_execution_receipt(
        self, scope: "TurnScopeIdentity", *, session_key: str,
        execution_id: str, request_key: str, request_digest: str, owner_id: str, token: str, duration: float, split: bool = False,
    ) -> "TurnCoordination | None":
        """Fence and resume only an existing published execution with its original identity."""
        from dataclasses import replace
        from datetime import timedelta

        from ._turn_sql import (
            STANDALONE,
            SqlTurnNotOwned,
            SqlTurnRows,
            turn_hex,
            turn_session_address,
        )

        active = active_state_scope()
        if active is None or not active.writable or not is_active_state_transaction(self):
            raise StateTransactionNestingError("native recovery requires its source write boundary")
        result = await self._read_native_execution_receipt(scope, route="execution", identity=execution_id, split=split)
        if result is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "native_execution_receipt", "reason": "execution_receipt_missing"},
            )
        row, proof, observed = result
        if (proof.session_key, proof.request_key, proof.request_digest) != (session_key, request_key, request_digest):
            raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
        if row["kind"] != "execution":
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "native_execution_receipt", "reason": "receipt_not_published_as_execution"},
            )
        if observed is not None and not observed.expired:
            return proof.coordination(scope)
        if proof.owner_id == owner_id:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        kind, slot = turn_session_address(session_key)
        route = turn_hex(request_key, TURN_REQUEST_MAX_BYTES)
        turn_hex(owner_id, 32)
        next_token = turn_hex(token, 32)
        if kind != STANDALONE:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if row["turn_request_route"] != route:
            # An archived standalone receipt no longer owns the request highwater.
            raise AIError(ErrorCode.STORAGE_CONFLICT)

        source = SqlTurnRows(self._metadata, self._store_key, scope, coowned=True)
        table = self._table("ai_execution_records")
        c = table.c
        revision = row["turn_revision"]
        exact = (
            source._execution_address(table, execution_id), c.kind == "execution",
            c.turn_slot_kind == kind, c.turn_slot_key == slot, c.turn_fence == proof.fence,
            c.turn_request_route == row["turn_request_route"], c.turn_token == row["turn_token"],
            c.turn_receipt.is_not(None),
        )
        dialect = self._context.dialect
        try:
            locked = await self._execute(table.update().where(
                *exact, c.turn_revision == revision,
            ).values(turn_revision=c.turn_revision + 1))
            if locked.rowcount != 1:
                raise SqlTurnNotOwned()
            fence = proof.fence + 1
            if fence > 2**63 - 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "native_execution_regrant_fence_overflow"},
                )
            receipt = {
                "owner_id": owner_id, "request_digest": request_digest,
                "receipt_id": token, "receipt_kind": "claim", "cancel_requested": proof.cancel_requested,
            }
            clock = dialect.read_snapshot_time_expression()
            # Fresh database time after obtaining the exact row lock; the old token is replaced rather than copied or re-issued.
            expired = () if not proof.active else (~source._deadline_is_live(clock, sqlite=dialect.single_writer),)
            written = await self._execute(table.update().where(
                *exact, c.turn_revision == revision + 1, *expired,
            ).values(
                turn_token=next_token, turn_fence=fence, turn_request_route=route,
                turn_expiry=_initial_turn_deadline(dialect, timedelta(seconds=duration)), turn_receipt=receipt,
            ))
            if written.rowcount != 1:
                raise SqlTurnNotOwned()
        except BaseException as error:
            self._abort_mutation(error)
            raise
        return replace(proof, owner_id=owner_id, fence=fence, receipt_id=token,
                       receipt_kind="claim", active=True).coordination(scope, token=token)

    async def _read_native_execution_receipt(
        self, scope: "TurnScopeIdentity", *, route: "Route", identity: str, split: bool = False,
        lease: tuple[str, str, str, int] | None = None,
    ) -> "tuple[Mapping[str, object], SqlTurnProof, SqlTurnObservation | None] | None":
        """Read an exact indexed route; row fields remain invisible to business readers."""
        from ._turn_sql import SqlTurnRows

        if not is_active_state_transaction(self):
            raise StateTransactionNestingError("standalone authority read requires its SQL boundary")
        if split:
            from ._split_turn_anchor import SplitSessionTurnTransactions
            return await SplitSessionTurnTransactions(self, scope).read(route=route, identity=identity, lease=lease)
        if route == "session":
            return None
        source = SqlTurnRows(self._metadata, self._store_key, scope, coowned=True)
        dialect = self._context.dialect
        record = (await self._execute(source.select_standalone_execution_receipt(
            route=route, identity=identity, clock=dialect.read_snapshot_time_expression(),
        ))).mappings().one_or_none()
        if record is None:
            return None
        proof, observation = source.parse_standalone_control_receipt(record, decode_time=dialect.decode_database_time)
        return record, proof, observation

    async def _change_native_execution_receipt(
        self, scope: "TurnScopeIdentity", *, execution_id: str, receipt: str,
        kind: "Literal['renew', 'cancel', 'release']", lease: tuple[str, str, str, int] | None,
        duration: float | None = None, split: bool = False,
    ) -> "TurnCoordination | bool | None":
        """Change token, source-clock lease or retained receipt in the same Execution row."""
        from datetime import timedelta

        from sqlalchemy import update

        from ._turn_sql import SESSION, SqlTurnNotOwned, SqlTurnRows, turn_hex

        active = active_state_scope()
        if active is None or not active.writable or not is_active_state_transaction(self):
            raise StateTransactionNestingError("standalone authority mutation requires its SQL write boundary")
        result = await self._read_native_execution_receipt(scope, route="execution", identity=execution_id, split=split, lease=lease)
        if result is None:
            return None
        row, proof, observed = result
        if split and row["turn_slot_kind"] == SESSION:
            from ._split_turn_anchor import SplitSessionTurnTransactions
            return await SplitSessionTurnTransactions(self, scope).change(
                execution_id=execution_id, receipt=receipt, kind=kind,
                lease=lease, duration=duration, loaded=result, inline_deadline=_initial_turn_deadline,
            )
        if observed is None or observed.expired:
            return None
        token = row["turn_token"].decode("ascii")
        if (lease is None and kind != "cancel") or (
            lease is not None and lease != (proof.session_key, proof.request_key, token, proof.fence)
        ):
            return None
        turn_hex(receipt, 32)
        if kind == "renew" and duration is None:
            raise ValueError("renewal requires a lease duration")
        source = SqlTurnRows(self._metadata, self._store_key, scope, coowned=True)
        dialect = self._context.dialect
        clock = dialect.read_snapshot_time_expression()
        try:
            locked = await self._execute(source.control_guard(
                session_key=proof.session_key, execution_id=execution_id, token=token, fence=proof.fence,
                revision=observed.slot_revision,
            ))
            if locked.rowcount != 1:
                raise SqlTurnNotOwned()
            revision = observed.slot_revision + 1
            if kind == "release":
                written = await self._execute(source.park_standalone_control(
                    proof, token=token, revision=revision, receipt=receipt, kind="release",
                    clock=clock, sqlite=dialect.single_writer,
                ))
                if written.rowcount != 1:
                    raise SqlTurnNotOwned()
                return True
            table = self._table("ai_execution_records")
            values = {"turn_receipt": {
                "owner_id": proof.owner_id, "request_digest": proof.request_digest,
                "receipt_id": receipt, "receipt_kind": kind,
                "cancel_requested": kind == "cancel" or proof.cancel_requested,
            }}
            if kind == "renew":
                now = await self._context.run_statement(dialect.database_current_time(self._session))
                values["turn_expiry"] = now + timedelta(seconds=duration)
            written = await self._execute(update(table).where(
                source._execution_address(table, execution_id),
                table.c.turn_token == turn_hex(token, 32), table.c.turn_fence == proof.fence,
                table.c.turn_revision == revision,
                table.c.turn_request_route == turn_hex(proof.request_key, TURN_REQUEST_MAX_BYTES),
                source._deadline_is_live(clock, sqlite=dialect.single_writer),
            ).values(**values))
            if written.rowcount != 1:
                raise SqlTurnNotOwned()
        except BaseException as error:
            self._abort_mutation(error)
            raise
        if kind == "cancel":
            return True
        return proof.coordination(scope, token=token)

    async def _confirm_native_execution_receipt(
        self, scope: "TurnScopeIdentity", *, execution_id: str, receipt: str,
        kind: "Literal['claim', 'renew', 'cancel', 'release', 'expire']",
        expected_claim: tuple[str, str, str, str] | None = None, split: bool = False,
    ) -> "TurnCoordination | bool | None":
        """Reconcile only the exact retained operation receipt after unknown commit."""
        result = await self._read_native_execution_receipt(scope, route="execution", identity=execution_id, split=split)
        if result is None:
            return None
        row, proof, observed = result
        if (proof.receipt_id, proof.receipt_kind) != (receipt, kind):
            return None
        if expected_claim is not None and (
            proof.session_key, proof.request_key, proof.request_digest, proof.owner_id
        ) != expected_claim:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "native_execution_confirm_claim_mismatch"},
            )
        if kind in ("release", "expire"):
            return True if not proof.active else None
        if observed is None or observed.expired:
            return None
        if kind == "cancel":
            return True if proof.cancel_requested else None
        return proof.coordination(scope, token=row["turn_token"].decode("ascii"))

    async def require_execution_authority(
        self, authority: "ExecutionAuthority", *, revision: int | None = None,
    ) -> int | None:
        """Use the unavoidable Execution CAS as the row lock where possible."""
        from sqlalchemy import select, update

        from ._execution_authority import SourceTurnRevoked

        active = active_state_scope()
        if active is None or not active.writable or not is_active_state_transaction(self):
            raise StateTransactionNestingError("execution authority requires its active SQL mutation")
        table = self._table("ai_execution_records")
        exact = authority.owner_matches(table, self._store_key)
        try:
            if revision is None and authority.key not in self._guarded_record_revisions:
                protected = await self._execute(update(table).where(exact).values(turn_revision=table.c.turn_revision + 1))
                if protected.rowcount != 1:
                    raise SourceTurnRevoked()
            guarded = None if revision is None else await self.guard_record_revision(
                authority.key, expected_storage_revision=revision, turn_predicate=exact,
            )
            dialect = self._context.dialect
            # Fresh after the row lock (including uncommitted concurrent renewal).
            # Never use the UPDATE's statement-start clock as permission.
            clock = dialect.read_snapshot_time_expression()
            audit = (() if type(dialect) not in (SQLiteDialect, PostgreSQLDialect, MySQLDialect)
                     else (dialect.write_audit_time_expression().label("audit_at"),))
            row = (await self._execute(select(table.c.turn_expiry, clock.label("now"), *audit).where(exact))).one_or_none()
            if row is None:
                raise SourceTurnRevoked()
            if row.turn_expiry is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "turn_lease_expiry_missing"},
                )
            if dialect.decode_database_time(row.turn_expiry) <= dialect.decode_database_time(row.now):
                raise SourceTurnRevoked()
            if audit:
                self._clock.observe(dialect.decode_database_time(row.audit_at))
            return guarded
        except BaseException as error:
            self._abort_mutation(error)
            raise

    async def insert_execution_shell(self, authority: "ExecutionAuthority", *, expiry: "datetime | ColumnElement",
        receipt_values: dict[str, object] | None = None) -> int:
        """Create the execution's authoritative row without making it business-visible."""
        from sqlalchemy import insert

        active = active_state_scope()
        if active is None or not active.writable or not is_active_state_transaction(self):
            raise StateTransactionNestingError("execution shell requires its active SQL mutation")
        table = self._table("ai_execution_records")
        if isinstance(expiry, datetime):
            values = authority.shell_values(store_key=self._store_key, expiry=expiry)
        else:
            # shell_values owns canonical record fields; only expiry is a SQL
            # expression for the native deferred source-clock grant.
            values = authority.shell_values(store_key=self._store_key, expiry=datetime.now(timezone.utc))
            values["turn_expiry"] = expiry
        if receipt_values is not None:
            if receipt_values.keys() != {"turn_request_route", "turn_receipt"}:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "shell_control_receipt_fields_invalid"},
                )
            values.update(receipt_values)
        result = await self._execute(insert(table).values(values))
        self._record_cache[authority.key] = None
        (control_id,) = result.inserted_primary_key
        if type(control_id) is not int:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "shell_control_id_missing"},
            )
        return control_id

    async def insert_execution_with_authority(
        self, authority: "ExecutionAuthority", record: StoredRecord, *, expiry: datetime | timedelta,
        receipt_values: dict[str, object] | None = None, shell_revision: tuple[int, int] | None = None,
    ) -> int:
        from sqlalchemy import insert, update

        from ._turn_sql import STANDALONE, SqlTurnNotOwned, turn_session_address

        if not is_active_state_transaction(self):
            raise StateTransactionNestingError("execution source publication requires its SQL mutation")
        if record.key != authority.key or record.kind != "execution":
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        validate_record_identity(record)
        table = self._table("ai_execution_records")
        values, = _sql_rows._record_insert_rows(table.name, (record,), self._store_key)
        deadline = (_initial_turn_deadline(self._context.dialect, expiry)
                    if isinstance(expiry, timedelta) else expiry)
        try:
            if receipt_values is not None:
                if receipt_values.keys() != {"turn_request_route", "turn_receipt"}:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "authorized_control_receipt_fields_invalid"},
                    )
                values.update(receipt_values)
            write = {**values, **authority.authority_values(), "turn_expiry": deadline}
            if shell_revision is None:
                result = await self._execute(insert(table).values(write))
                (control_id,) = result.inserted_primary_key
            else:
                kind, route = turn_session_address(authority.slot)
                if kind != STANDALONE or receipt_values is None or receipt_values["turn_request_route"] != route:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                control_id, revision = shell_revision
                c = table.c
                exact = (
                    c.store_key == self._store_key, c.key_locator == _sql_rows._key_locator(record.key), c.key == record.key,
                    c.id == control_id, c.kind == EXECUTION_SHELL_KIND, c.turn_slot_kind == kind, c.turn_slot_key == route,
                    c.turn_request_route == route, c.turn_token.is_(None), c.turn_fence == authority.fence - 1,
                    c.turn_revision == revision, c.turn_receipt.is_not(None),
                )
                # Lock the parked owner before computing any deadline on an
                # engine whose snapshot clock anchors to the statement start.
                guarded = await self._execute(update(table).where(*exact).values(turn_revision=c.turn_revision + 1))
                if guarded.rowcount != 1:
                    raise SqlTurnNotOwned()
                promoted = await self._execute(update(table).where(
                    c.id == control_id, c.turn_revision == revision + 1,
                ).values(**write, turn_revision=c.turn_revision + 1))
                if promoted.rowcount != 1:
                    raise SqlTurnNotOwned()
            if type(control_id) is not int:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "authorized_control_id_missing"},
                )
            self._stage_native_record_owner(record, inserting=True)
        except BaseException as error:
            self._abort_mutation(error)
            raise
        self._guarded_record_revisions[record.key] = record.storage_revision
        self._record_cache[record.key] = record
        return control_id

    async def publish_execution_shell(self, authority: "ExecutionAuthority", record: StoredRecord) -> None:
        """Replace only the hidden domain projection, leaving the original lease in place."""
        from sqlalchemy import func, update

        active = active_state_scope()
        if active is None or not active.writable or not is_active_state_transaction(self):
            raise StateTransactionNestingError("execution shell publication requires its active SQL mutation")
        if record.key != authority.key or record.kind != "execution":
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        validate_record_identity(record)
        table = self._table("ai_execution_records")
        exact_shell = authority.owner_matches(table, self._store_key) & (table.c.kind == EXECUTION_SHELL_KIND)
        try:
            guarded = await self._execute(update(table).where(exact_shell).values(turn_revision=table.c.turn_revision + 1))
            if guarded.rowcount != 1:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            # This typed fresh-time check runs after the authority row UPDATE,
            # including when that UPDATE waited on an unchanged source row.
            clock = self._context.dialect.read_snapshot_time_expression()
            expiry = table.c.turn_expiry
            live = (func.julianday(expiry) > func.julianday(clock)
                    if self._context.dialect.single_writer else expiry > clock)
            values, = _sql_rows._record_insert_rows(table.name, (record,), self._store_key)
            values.pop("turn_request_route")
            values.pop("turn_occupied_route")
            # Physical and logical addresses are unchanged, including the SQL id.
            promoted = await self._execute(update(table).where(exact_shell, live).values(**values))
            if promoted.rowcount != 1:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            self._stage_native_record_owner(record, inserting=True)
        except BaseException as error:
            self._abort_mutation(error)
            raise
        self._guarded_record_revisions[record.key] = record.storage_revision
        self._record_cache[record.key] = record

    async def read_joined_records(
        self, context: SqlStorageContext, statement: "Select", *, keys: Sequence[bytes] = (),
        sequence_keys: Sequence[bytes] = (),
    ) -> tuple[tuple[StoredRecord, Mapping[str, object]], ...]:
        from sqlalchemy.sql import Select, visitors
        from sqlalchemy.sql.dml import UpdateBase
        from sqlalchemy.sql.elements import TextClause
        from sqlalchemy.sql.selectable import ForUpdateArg

        if (not isinstance(statement, Select) or context.engine is not self._context.engine
                or context.closed or self._context.closed or not is_active_state_transaction(self)
                or any(isinstance(node, (UpdateBase, TextClause, ForUpdateArg))
                       for node in visitors.iterate(statement))):
            raise StateTransactionNestingError("joined records require a read-only SQL plan in their active boundary")
        missing_sequences = tuple(dict.fromkeys(
            key for key in map(validate_stream_key, sequence_keys) if key not in self._sequence_cache
        ))
        rows = (await self._execute(statement)).mappings().all()
        result: list[tuple[StoredRecord, Mapping[str, object]]] = []
        sequences: dict[bytes, int] = {}
        for row in rows:
            if "key" not in row and {"store_key", "sha256", "message", "compression", "raw_size", "gc_revision"}.issubset(row):
                from ._step_payload_owner import payload_record_from_row
                if self._store_key != STATE_GROUP_ARCHIVE_KEY:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "joined_record_archive_store_mismatch"},
                    )
                record = payload_record_from_row(row)
            else:
                if row["store_key"] != self._store_key:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "joined_record_store_mismatch"},
                    )
                record = _sql_rows._record_from_row(row)
            if missing_sequences:
                for key, column in zip(run_counter_streams(record.key, store_key=self._store_key), RUN_COUNTER_COLUMNS):
                    if key in missing_sequences:
                        if column not in row:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "sql", "reason": "joined_record_locator_column_missing"},
                            )
                        value = row[column]
                        sequences[key] = 0 if value is None else _row_nonnegative_int(value)
            self._record_cache[record.key] = record
            result.append((record, row))
        self._sequence_cache.update({key: sequences.get(key, 0) for key in missing_sequences})
        for key in keys:
            self._record_cache.setdefault(key, None)
        return tuple(result)

    async def read_joined_facts(
        self, context: SqlStorageContext, statement: "Select",
    ) -> tuple[tuple[StoredFact, Mapping[str, "SqlValue"]], ...]:
        from sqlalchemy.sql import Select, visitors
        from sqlalchemy.sql.dml import UpdateBase
        from sqlalchemy.sql.elements import TextClause
        from sqlalchemy.sql.selectable import ForUpdateArg

        if (not isinstance(statement, Select) or context.engine is not self._context.engine
                or context.closed or self._context.closed
                or context.dialect.name != self._context.dialect.name
                or not is_active_state_transaction(self)
                or any(isinstance(node, (UpdateBase, TextClause, ForUpdateArg))
                       for node in visitors.iterate(statement))):
            raise StateTransactionNestingError(
                "joined facts require a read-only SQL plan in their active boundary"
            )
        rows = (await self._execute(statement)).mappings().all()
        result: list[tuple[StoredFact, Mapping[str, "SqlValue"]]] = []
        for row in rows:
            if row["store_key"] != self._store_key:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "joined_fact_store_mismatch"},
                )
            result.append((_sql_rows._fact_from_row(row), row))
        return tuple(result)

    def observe_mutation(self, callback: Callable[[bool], None]) -> None:
        if self._observers is None or (not is_active_state_transaction(self) or active_state_scope() is None or not active_state_scope().writable):
            raise StateTransactionNestingError("commit observer requires its active writable SQL boundary")
        self._observers.append(callback)

    async def run_sql(
        self, context: SqlStorageContext,
        callback: Callable[["AsyncSession"], Awaitable[ValueT]],
    ) -> ValueT:
        active = active_state_scope()
        if (context.engine is not self._context.engine or context.closed or self._context.closed
                or context.dialect.name != self._context.dialect.name
                or active is None or not active.writable
                or active.task is not asyncio.current_task()
                or not any(transaction is self for transaction in active.transactions.values())):
            raise StateTransactionNestingError(
                "prepared SQL requires its own active writable storage group transaction"
            )
        try:
            return await callback(self._session)
        except BaseException as error:
            self._abort_mutation(error)
            raise

    def _stage_native_owner(
        self, kind: str, identity: Sequence[str | int | bytes], data: object | None, *,
        state: object = None, inserting: bool = False,
    ) -> None:
        if self._native_content_index:
            from ._native_content_index import stage_owner
            stage_owner(self._session, kind, self._store_key, identity, data, state=state, inserting=inserting)
        elif data is not None:
            from ._archive_closure import iter_native_message_roots
            if next(iter_native_message_roots(data), None) is not None:
                error = AIError(
                    ErrorCode.STORAGE_CAPABILITY_MISSING,
                    "Native content owners require an explicitly provisioned native content tables",
                )
                self._abort_mutation(error)
                raise error

    def _native_record_owner_data(self, record: StoredRecord) -> object:
        from .captures import CAPTURE_RECORD_KINDS, capture_retention_value

        # Content rows own payload objects, never native message roots.
        return (None if record.kind == "archive_content" else
                capture_retention_value(record) if record.kind in CAPTURE_RECORD_KINDS else record.data)

    async def capture_observed_retention_roots(self, stored: StoredRecord) -> Callable[[], None] | None:
        """Co-read the audit clock and immutable roots for an observed close."""
        dialect = self._context.dialect
        if (not self._native_content_index or self._clock._now is not None
                or type(dialect) not in (SQLiteDialect, MySQLDialect, PostgreSQLDialect)):
            return None

        from ._archive_closure import iter_native_message_roots
        from ._native_content_index import capture_retention_root_evidence

        try:
            native = tuple(iter_native_message_roots(stored.data))
        except (AIError, TypeError, ValueError):
            # Preserve the normal post-CAS malformed-owner failure order.
            return None
        stores = {root.store_key for root in native}
        roots = tuple(sorted({span.first for root in native for span in root.slices}))
        if len(stores) != 1 or not 1 <= len(roots) <= 128:
            return None
        observed_at, activate = await capture_retention_root_evidence(
            self._session, self._execute,
            store=next(iter(stores)), roots=roots, audit_time=dialect.write_audit_time_expression(),
        )
        self._clock.observe(dialect.decode_database_time(observed_at))
        return activate

    def _stage_native_record_owner(
        self, record: StoredRecord, *, inserting: bool = False, previous: StoredRecord | None = None,
    ) -> None:
        data = self._native_record_owner_data(record)
        if previous is not None:
            from ._archive_closure import iter_native_message_roots
            # The successful owner CAS validates the transaction's old revision.
            # An update without Native roots needs no publication validation.
            if (next(iter_native_message_roots(self._native_record_owner_data(previous)), None) is None
                    and next(iter_native_message_roots(data), None) is None):
                return
        self._stage_native_owner(record_owner_edge(record.key), (validate_record_key(record.key),), data, state=record.state, inserting=inserting)



    def _abort_mutation(self, error: BaseException) -> None:
        if self._mutation_error is None:
            self._mutation_error = error

    async def _execute(
        self,
        statement: "Executable",
        parameters: Mapping[str, object] | Sequence[Mapping[str, object]] | None = None,
    ) -> "Result[tuple[object, ...]]":
        try:
            return await self._context.run_statement(
                self._session.execute(statement, parameters)
            )
        except asyncio.CancelledError as error:
            # Statement cancellation can arrive after the database applied the write.
            if getattr(statement, "is_dml", False):
                self._abort_mutation(error)
            raise

    async def now(self) -> datetime:
        return await self._clock.now()

    async def get_record(self, key: bytes) -> StoredRecord | None:
        from sqlalchemy import select

        validate_record_key(key)
        if key in self._record_cache:
            return self._record_cache[key]
        if self._is_payload_key(key):
            value = (await self._payload_owner().read((key,))).get(key)
            self._record_cache[key] = value
            return value
        table = record_owner_rows(self._metadata, keys=(key,))
        row = (
            (
                await self._execute(
                    select(*record_owner_columns(table)).where(
                        table.c.store_key == self._store_key,
                        _sql_rows._locator_column(table.c.key) == _sql_rows._key_locator(validate_record_key(key)),
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            self._record_cache[key] = None
            self._sequence_cache.update({stream: 0 for stream in run_counter_streams(key, store_key=self._store_key)})
            return None
        if row is not None and row["key"] != key:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "record_lookup_key_mismatch"},
            )
        value = _sql_rows._record_from_row(row)
        self._record_cache[key] = value
        return value

    async def observe_record(self, key: bytes) -> tuple[StoredRecord, datetime] | None:
        """Observe a control record and its clock in the first consistent read."""
        from sqlalchemy import select

        validate_record_key(key)
        table = record_owner_rows(self._metadata, keys=(key,))
        dialect = self._context.dialect
        row = (await self._execute(
            select(*record_owner_columns(table), dialect.read_snapshot_time_expression().label("observed_at")).where(
                table.c.store_key == self._store_key, _sql_rows._locator_column(table.c.key) == _sql_rows._key_locator(key),
            )
        )).mappings().one_or_none()
        if row is None:
            return None
        if row["key"] != key:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "observed_record_key_mismatch"},
            )
        value = _sql_rows._record_from_row(row)
        self._record_cache[key] = value
        return value, dialect.decode_database_time(row["observed_at"])

    async def get_records(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredRecord]:
        from sqlalchemy import select

        if not keys:
            return {}

        unique_keys = tuple(dict.fromkeys(validate_record_key(key) for key in keys))
        missing = tuple(key for key in unique_keys if key not in self._record_cache)
        payload_keys = tuple(key for key in missing if self._is_payload_key(key))
        if payload_keys:
            record_keys = tuple(key for key in missing if key not in payload_keys)
            if (record_keys and len(missing) <= 64
                    and type(self._context.dialect) in (SQLiteDialect, MySQLDialect, PostgreSQLDialect)):
                return await self._read_mixed_records(unique_keys, record_keys, payload_keys)
            found = await self._payload_owner().read(payload_keys)
            self._record_cache.update((key, found.get(key)) for key in payload_keys)
            missing = record_keys
        table = record_owner_rows(self._metadata, keys=missing or unique_keys)
        rows = ()
        if missing:
            rows = (
                (
                    await self._execute(
                        select(*record_owner_columns(table)).where(
                            table.c.store_key == self._store_key,
                            _sql_rows._locator_column(table.c.key).in_(tuple(_sql_rows._key_locator(key) for key in missing))
                        )
                    )
                )
                .mappings()
                .all()
            )
        if any(row["key"] not in missing for row in rows):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "record_batch_key_mismatch"},
            )
        values = tuple(_sql_rows._record_from_row(row) for row in rows)
        self._record_cache.update({value.key: value for value in values})
        for key in missing:
            self._record_cache.setdefault(key, None)
        return {
            key: value
            for key in unique_keys
            if (value := self._record_cache[key]) is not None
        }

    async def _read_mixed_records(
        self, requested: Sequence[bytes], record_keys: Sequence[bytes], payload_keys: Sequence[bytes],
    ) -> Mapping[bytes, StoredRecord]:
        from sqlalchemy import literal, or_, select, union_all

        from ._step_payload_owner import payload_record_from_row

        owner = self._payload_owner()
        record_table = record_owner_rows(self._metadata, keys=record_keys)
        columns = record_owner_columns(record_table)
        payload_names = tuple(column.name for column in owner.table.c)
        records = select(
            literal(0).label("typed_payload"), *columns,
            *(literal(None, type_=column.type).label("typed_" + column.name) for column in owner.table.c),
        ).where(
            record_table.c.store_key == self._store_key,
            _sql_rows._locator_column(record_table.c.key).in_(tuple(_sql_rows._key_locator(key) for key in record_keys)),
        )
        payloads = select(
            literal(1).label("typed_payload"),
            *(literal(None, type_=column.type).label(column.name) for column in columns),
            *(column.label("typed_" + column.name) for column in owner.table.c),
        ).where(or_(*(owner.condition(key) for key in payload_keys)))
        rows = tuple((await self._execute(union_all(records, payloads))).mappings())

        # Use the same physical owners and decoders as the separate reads.
        # In particular, an address hit is not proof of valid payload metadata.
        found = {}
        for row in rows:
            if row["typed_payload"]:
                record = payload_record_from_row({name: row["typed_" + name] for name in payload_names})
                if record.key not in payload_keys:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "mixed_payload_key_mismatch"},
                    )
                found[record.key] = record
        for row in rows:
            if not row["typed_payload"]:
                if row["key"] not in record_keys:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "mixed_record_key_mismatch"},
                    )
                record = _sql_rows._record_from_row(row)
                found[record.key] = record
        self._record_cache.update((key, found.get(key)) for key in (*payload_keys, *record_keys))
        return {
            key: value
            for key in requested
            if (value := self._record_cache[key]) is not None
        }

    async def read_record_subjects(
        self, *, scope_key: bytes, kind: str, subject_ids: Sequence[str],
    ) -> tuple[StoredRecord, ...]:
        validate_relation_key(scope_key)
        subjects = tuple(dict.fromkeys(subject_ids))
        if not subjects:
            return ()
        from sqlalchemy import LargeBinary, and_, cast, select

        subject_values = tuple(validate_resource_id(subject).encode("utf-8") for subject in subjects)
        table = record_owner_rows(self._metadata, kind=kind)
        records: list[StoredRecord] = []
        for offset in range(0, len(subjects), _RECORD_SUBJECT_READ_BATCH_SIZE):
            # Keep selective scope/subject discovery separate from partition lookup.
            # The binary cast prevents partition equality from being pushed into
            # this stage and selecting a broad store-prefix index on fresh stats.
            matches = select(table.c.store_key, table.c.key_locator, table.c.key).where(
                _sql_rows._key_matches(table.c.scope_key, scope_key),
                table.c.subject_id.in_(subject_values[offset:offset + _RECORD_SUBJECT_READ_BATCH_SIZE]),
            ).distinct().subquery("subject_matches")
            rows = (await self._execute(select(table).select_from(matches.join(table, and_(
                table.c.store_key == cast(matches.c.store_key, LargeBinary),
                table.c.key_locator == matches.c.key_locator,
                table.c.key == matches.c.key,
            ))).where(table.c.store_key == self._store_key, table.c.kind == kind))).mappings().all()
            records.extend(_sql_rows._record_from_row(row) for row in rows)
        records.sort(key=lambda record: (record.sort_key, record.key))
        self._record_cache.update((record.key, record) for record in records)
        return tuple(records)

    async def read_archive_frontiers(
        self, *, scope_key: bytes, requests: Sequence[ArchiveNodeRead],
        content_keys: Sequence[bytes] = (),
    ) -> Mapping[bytes, StoredRecord] | None:
        dialect = self._context.engine.dialect
        if dialect.name not in {"sqlite", "mysql", "postgresql"}:
            return None
        validate_relation_key(scope_key)
        merged: dict[bytes, ArchiveNodeRead] = {}
        for request in requests:
            previous = merged.get(request.key)
            merged[request.key] = request if previous is None else ArchiveNodeRead(
                request.key, request.metadata_slots | previous.metadata_slots,
                request.content_slots | previous.content_slots,
            )
        all_direct = tuple(dict.fromkeys(content_keys))
        payload_keys = tuple(key for key in all_direct if self._is_payload_key(key))
        direct = tuple(key for key in all_direct if key not in payload_keys)
        for key in direct:
            validate_record_key(key)
        result: dict[bytes, StoredRecord] = dict(await self.get_records(payload_keys))
        for nodes, contents in self._archive_read_batches(tuple(merged.values()), direct):
            statement = self._archive_read_statement(scope_key, nodes, contents)
            compiled = statement.compile(dialect=dialect, compile_kwargs={"render_postcompile": True})
            parameter_count = len(compiled.params) if compiled.positiontup is None else len(compiled.positiontup)
            if parameter_count > _ARCHIVE_READ_BIND_BUDGET:
                raise ValueError("archive read exceeds the SQL parameter budget")
            rows = (await self._execute(statement)).mappings().all()
            for row in rows:
                # An absent optional edge contributes no record to the mapping.
                if row["key"] is None:
                    continue
                record = _sql_rows._record_from_row(row)
                result[record.key] = self._record_cache[record.key] = record
        if self._store_key == STATE_GROUP_ARCHIVE_KEY and any(item.content_slots for item in requests):
            from ._archive import archive_scope_parts
            namespace, tenant_id = archive_scope_parts(scope_key)
            nodes = {row.sort_key.decode(): row for row in result.values() if row.kind == "archive_sequence"}
            needed = []
            for request in requests:
                current = result.get(request.key)
                if current is None:
                    continue
                for slot, field in ((ArchiveNodeSlot.SELF, None), (ArchiveNodeSlot.LEFT, "left"),
                                    (ArchiveNodeSlot.RIGHT, "right"), (ArchiveNodeSlot.NEXT, "next")):
                    if not request.content_slots & slot:
                        continue
                    node = current if field is None else nodes.get(current.data.get(field))
                    identity = None if node is None else node.data.get("content")
                    if isinstance(identity, str) and identity.startswith("execution-payload:"):
                        needed.append(record_key(namespace, tenant_id, "archive", "archive_content", (identity,)))
            result.update(await self.get_records(tuple(dict.fromkeys(needed))))
        return result

    @classmethod
    def _archive_read_batches(
        cls, requests: Sequence[ArchiveNodeRead], content_keys: Sequence[bytes],
    ) -> Iterator[tuple[tuple[ArchiveNodeRead, ...], tuple[bytes, ...]]]:
        owner_count = 1
        available = _ARCHIVE_READ_BIND_BUDGET - owner_count * _ARCHIVE_READ_FIXED_BINDS
        nodes: list[ArchiveNodeRead] = []
        contents: list[bytes] = []
        used = 0
        for request in requests:
            # Each physical owner lookup repeats the bounded identity query.
            cost = owner_count * 2 * (int(request.metadata_slots).bit_count() + int(request.content_slots).bit_count())
            if cost > available:
                raise ValueError("archive read parameter budget cannot fit one node")
            if used + cost > available:
                yield tuple(nodes), tuple(contents)
                nodes, contents, used = [], [], 0
            nodes.append(request)
            used += cost
        for key in content_keys:
            if used + 2 > available:
                yield tuple(nodes), tuple(contents)
                nodes, contents, used = [], [], 0
            contents.append(key)
            used += 2
        if nodes or contents:
            yield tuple(nodes), tuple(contents)

    def _archive_link(self, column: "ColumnElement", field: str) -> "ColumnElement":
        from sqlalchemy import LargeBinary, cast, func
        from sqlalchemy.dialects.mysql import BINARY

        text = column[field].as_string()
        if self._context.dialect.name == "postgresql":
            return func.convert_to(text, "UTF8", type_=LargeBinary())
        return cast(text, BINARY() if self._context.dialect.name == "mysql" else LargeBinary())

    def _archive_read_statement(
        self, scope_key: bytes, requests: Sequence[ArchiveNodeRead], content_keys: Sequence[bytes],
    ) -> "Select | CompoundSelect":
        from sqlalchemy import and_, func, literal, select, union

        table = self._table("ai_state_records")
        current = table.alias("archive_current")
        current_scope = and_(current.c.store_key == self._store_key,
                             _sql_rows._key_matches(current.c.scope_key, scope_key), current.c.kind == "archive_sequence",
                             current.c.scan_kind == literal("k:archive_sequence", literal_execute=True))
        branches = []
        for slot, field in ((ArchiveNodeSlot.SELF, None), (ArchiveNodeSlot.LEFT, "left"),
                            (ArchiveNodeSlot.RIGHT, "right"), (ArchiveNodeSlot.NEXT, "next")):
            metadata_keys = tuple(validate_record_key(item.key) for item in requests if item.metadata_slots & slot)
            body_keys = tuple(validate_record_key(item.key) for item in requests if item.content_slots & slot)
            if not metadata_keys and not body_keys:
                continue
            identity = binary_sort_key(current.c.sort_key) if field is None else self._archive_link(current.c.payload_json, field)
            if metadata_keys:
                branches.append(select(literal("archive_sequence").label("kind"), identity.label("identity")).where(
                    current_scope, _sql_rows._keys_match(current.c.key, metadata_keys),
                ))
            if not body_keys:
                continue
            node, joined = current, current
            if field is not None:
                node = table.alias("archive_" + field)
                joined = current.outerjoin(node, and_(
                    node.c.store_key == self._store_key, _sql_rows._key_matches(node.c.scope_key, scope_key),
                    node.c.kind == "archive_sequence",
                    node.c.scan_kind == literal("k:archive_sequence", literal_execute=True), node.c.sort_prefix == func.substr(identity, 1, 128),
                    binary_sort_key(node.c.sort_key) == identity,
                ))
            branches.append(select(literal("archive_content").label("kind"),
                                   self._archive_link(node.c.payload_json, "content").label("identity"))
                            .select_from(joined).where(current_scope, _sql_rows._keys_match(current.c.key, body_keys)))
        selections = []
        if branches:
            keys = (branches[0] if len(branches) == 1 else union(*branches)).subquery("archive_record_keys")
            # Metadata-only frontiers cannot reference payload owners.
            owners = ("ai_state_records",)
            for owner in owners:
                targets = self._metadata.tables[owner]
                lookup = select(*record_owner_columns(targets)).select_from(keys.outerjoin(targets, and_(
                    targets.c.store_key == self._store_key, _sql_rows._key_matches(targets.c.scope_key, scope_key),
                    targets.c.kind == keys.c.kind, targets.c.scan_kind == literal("k:", literal_execute=True) + keys.c.kind,
                    targets.c.sort_prefix == func.substr(keys.c.identity, 1, 128),
                    binary_sort_key(targets.c.sort_key) == keys.c.identity,
                )))
                selections.append(lookup)
        # Direct content addresses already identify their physical owner. Do not
        # rediscover them through an unindexed content-identity join.
        for owner in dict.fromkeys(record_owner_table(key, store_key=self._store_key) for key in content_keys):
            owner_keys = tuple(validate_record_key(key) for key in content_keys
                               if record_owner_table(key, store_key=self._store_key) == owner)
            content = record_owner_rows(self._metadata, keys=owner_keys)
            selections.append(select(*record_owner_columns(content)).where(
                content.c.store_key == self._store_key, _sql_rows._key_matches(content.c.scope_key, scope_key),
                content.c.kind == "archive_content", _sql_rows._keys_match(content.c.key, owner_keys),
            ))
        return selections[0] if len(selections) == 1 else union(*selections)

    async def insert_record(self, record: StoredRecord) -> None:
        await self.insert_records((record,))

    async def insert_records(self, records: Sequence[StoredRecord]) -> None:
        await self._insert_records(records)

    async def _insert_records(self, records: Sequence[StoredRecord]) -> None:
        values = tuple(records)
        owners = tuple(dict.fromkeys(record_owner_table(record.key, store_key=self._store_key) for record in values))
        if len(owners) > 1:
            try:
                for owner in owners:
                    batch = tuple(record for record in values if record_owner_table(record.key, store_key=self._store_key) == owner)
                    await self._insert_records(batch)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            return
        if owners == ("ai_messages",):
            try:
                if len({record.key for record in values}) != len(values):
                    raise ValueError("duplicate payload keys")
                await self._payload_owner().insert(values, immutable=False)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            for record in values:
                self._record_cache[record.key] = record
                self._guarded_record_revisions[record.key] = record.storage_revision
            return
        keys = [record.key for record in values]
        if len(keys) != len(set(keys)):
            raise ValueError("insert_records contains duplicate keys")
        if not values:
            return
        for record in values:
            validate_record_identity(record)
        from sqlalchemy import insert

        table = self._table(owners[0])
        rows = _sql_rows._record_insert_rows(owners[0], sorted(values, key=lambda value: value.key), self._store_key,
                                   dialect=self._context.dialect.name)
        projected = any(column in rows[0] for column in CONTENT_REFERENCE_COLUMNS.get(owners[0], ()))
        batch_size = (_sql_rows._GROUP_RECORD_BIND_BUDGET // len(rows[0])
                      if projected and self._context.dialect.name == "sqlite" else len(rows))
        try:
            for offset in range(0, len(rows), batch_size):
                await self._execute(insert(table).values(rows[offset:offset + batch_size]))
        except BaseException as error:
            if len(rows) > batch_size:
                self._abort_mutation(error)
            raise
        for record in values:
            self._stage_native_record_owner(record, inserting=True)
        self._log_batch("insert_records", len(values), (len(rows) + batch_size - 1) // batch_size)
        for record in values:
            self._guarded_record_revisions[record.key] = record.storage_revision
            self._record_cache[record.key] = record

    async def insert_immutable_records(self, records: Sequence[StoredRecord]) -> None:
        values = tuple(sorted(records, key=lambda record: record.key))
        if not values:
            return
        owners = tuple(dict.fromkeys(record_owner_table(record.key, store_key=self._store_key) for record in values))
        if len(owners) > 1:
            try:
                for owner in owners:
                    batch = tuple(record for record in values if record_owner_table(record.key, store_key=self._store_key) == owner)
                    await self.insert_immutable_records(batch)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            return
        if owners == ("ai_messages",):
            try:
                if len({record.key for record in values}) != len(values):
                    raise ValueError("duplicate payload keys")
                from ._step_payload_owner import payload_record_values
                pending = []
                for record in values:
                    cached = self._record_cache.get(record.key)
                    if (cached is not None and self._guarded_record_revisions.get(record.key)
                            == cached.storage_revision):
                        # Validate the candidate's shape, but this transaction
                        # already owns the unchanged content address.
                        payload_record_values(record)
                    else:
                        pending.append(record)
                if not pending:
                    return
                values = tuple(pending)
                inserted = await self._payload_owner().insert(values, immutable=True)
                # A mixed/unknown insertion count still invalidates this partition,
                # without inventing a physical revision for existing payloads.
                self._payloads_published = bool(values)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            for record in values:
                if record.key in inserted:
                    self._record_cache[record.key] = record
                    self._guarded_record_revisions[record.key] = record.storage_revision
                else:
                    # An ignored candidate is not an observation of the winner.
                    self._record_cache.pop(record.key, None)
            return
        try:
            if len({record.key for record in values}) != len(values):
                raise ValueError("insert_immutable_records contains duplicate keys")
            for record in values:
                validate_record_identity(record)
            prepared = _sql_rows._record_insert_rows(owners[0], values, self._store_key,
                                           dialect=self._context.dialect.name)
            batch_size = _IMMUTABLE_RECORD_BATCH_SIZE
            if self._context.dialect.name == "sqlite":
                batch_size = min(batch_size, _sql_rows._GROUP_RECORD_BIND_BUDGET // len(prepared[0]))
            for offset in range(0, len(prepared), batch_size):
                rows = prepared[offset:offset + batch_size]
                await self._context.run_statement(self._context.dialect.insert_immutable_many(
                    self._session, table=self._table(owners[0]), rows=rows,
                    index_elements=("store_key", "key_locator"), conflict_column="storage_revision",
                ))
        except BaseException as error:
            self._abort_mutation(error)
            raise
        for record in values:
            self._stage_native_record_owner(record, inserting=True)
            self._guarded_record_revisions[record.key] = record.storage_revision
            self._record_cache[record.key] = record

    async def guard_record(
        self, key: bytes, *, expected_storage_revision: int,
    ) -> StoredRecord | None:
        await self.get_record(key)
        revision = await self.guard_record_revision(key, expected_storage_revision=expected_storage_revision)
        return None if revision is None else await self.get_record(key)

    async def guard_record_revision(
        self, key: bytes, *, expected_storage_revision: int, turn_predicate: "ColumnElement[bool] | None" = None,
    ) -> int | None:
        if (
            isinstance(expected_storage_revision, bool)
            or not isinstance(expected_storage_revision, int)
            or expected_storage_revision < 0
        ):
            raise ValueError("expected_storage_revision must be a non-negative integer")
        if key in self._guarded_record_revisions:
            return self._guarded_record_revisions[key]
        from sqlalchemy import update

        if self._is_payload_key(key):
            if not await self._payload_owner().guard(key, expected_storage_revision):
                self._record_cache.pop(key, None)
                return None
            revision = expected_storage_revision + 1
            self._guarded_record_revisions[key] = revision
            cached = self._record_cache.get(key)
            if cached is not None and cached.storage_revision == expected_storage_revision:
                self._record_cache[key] = replace(cached, storage_revision=revision)
            else:
                self._record_cache.pop(key, None)
            return revision
        table = self._table(record_owner_table(key, store_key=self._store_key))
        result = await self._execute(
            update(table).where(
                table.c.store_key == self._store_key,
                _sql_rows._key_matches(table.c.key, validate_record_key(key)),
                table.c.storage_revision == expected_storage_revision,
                *(() if turn_predicate is None else (turn_predicate,)),
                *(() if table.name != "ai_execution_records" else (table.c.kind != EXECUTION_SHELL_KIND,)),
            ).values(storage_revision=expected_storage_revision + 1, updated_at=sql_audit_now())
        )
        if result.rowcount != 1:
            self._record_cache.pop(key, None)
            return None
        revision = expected_storage_revision + 1
        self._guarded_record_revisions[key] = revision
        cached = self._record_cache.get(key)
        if cached is not None and cached.storage_revision == expected_storage_revision:
            self._record_cache[key] = replace(cached, storage_revision=revision)
        else:
            self._record_cache.pop(key, None)
        return revision

    async def replace_record(
        self, record: StoredRecord, *, expected_storage_revision: int
    ) -> bool:
        try:
            await self.replace_records(
                (RecordReplacement(record, expected_storage_revision),)
            )
        except AIError as error:
            if error.code is ErrorCode.STORAGE_CONFLICT:
                return False
            raise
        return True

    async def replace_records(self, replacements: Sequence[RecordReplacement]) -> None:
        values = tuple(replacements)
        owners = tuple(dict.fromkeys(record_owner_table(record.record.key, store_key=self._store_key) for record in values))
        if len(owners) > 1:
            try:
                for owner in owners:
                    batch = tuple(record for record in values if record_owner_table(record.record.key, store_key=self._store_key) == owner)
                    await self.replace_records(batch)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            return
        if owners == ("ai_messages",):
            try:
                if len({item.record.key for item in values}) != len(values):
                    raise ValueError("duplicate payload replacements")
                for replacement in values:
                    current = await self.get_record(replacement.record.key)
                    if current is None or replacement.record.storage_revision != replacement.expected_storage_revision + 1:
                        raise AIError(ErrorCode.STORAGE_CONFLICT)
                    validate_record_replacement(current, replacement.record)
                    if not await self._payload_owner().replace(replacement.record, replacement.expected_storage_revision):
                        raise AIError(ErrorCode.STORAGE_CONFLICT)
                    self._record_cache[replacement.record.key] = replacement.record
                    self._guarded_record_revisions[replacement.record.key] = replacement.record.storage_revision
            except BaseException as error:
                self._abort_mutation(error)
                raise
            return
        keys = [replacement.record.key for replacement in values]
        if len(keys) != len(set(keys)):
            raise ValueError("replace_records contains duplicate keys")
        if not values:
            return
        ordered = tuple(sorted(values, key=lambda value: value.record.key))
        for replacement in ordered:
            validate_record_identity(replacement.record)
            if (
                replacement.record.storage_revision
                != replacement.expected_storage_revision + 1
            ):
                raise ValueError(
                    "replacement must increment storage_revision exactly once"
                )
        from sqlalchemy import and_, bindparam, case, literal, or_, update

        table = self._table(owners[0])
        mysql_state_blob = self._context.dialect.name == "mysql" and table.name == "ai_state_records"
        prepared = tuple(record_owner_values(owners[0], _sql_rows._record_values(value.record, mysql_state_blob=mysql_state_blob))
                         for value in ordered)
        columns = ("state", "scan_kind", "storage_revision", "lease_owner", "lease_fence",
                   "lease_expires_at", "payload_json", "payload_bytes",
                   *(column for column in CONTENT_REFERENCE_COLUMNS.get(owners[0], ())
                     if any(column in row for row in prepared)))
        identity_columns = tuple(name for name in ("scope_key", "parent_key", "subject_id", "kind", "sort_key") if name in table.c)
        columns = tuple(name for name in columns if name in table.c)
        executemany = self._context.dialect.prefer_update_executemany
        statement_count = 0
        batch_size = (_RECORD_REPLACE_BATCH_SIZE if executemany else
                      min(_RECORD_REPLACE_BATCH_SIZE, (_sql_rows._GROUP_RECORD_BIND_BUDGET - 1) // (2 * len(columns) + 10)))
        for offset in range(0, len(ordered), batch_size):
            batch = ordered[offset:offset + batch_size]
            rows = prepared[offset:offset + batch_size]
            parameters = None
            if executemany:
                statement = update(table).where(
                    table.c.store_key == self._store_key,
                    table.c.key_locator == bindparam("_replacement_locator"),
                    table.c.key == bindparam("_replacement_key"),
                    table.c.storage_revision == bindparam("_replacement_expected_storage_revision"),
                    *self._record_identity_conditions(table, {
                        column: bindparam(f"_identity_{column}") for column in identity_columns
                    }),
                ).values(**{column: bindparam(f"_replacement_{column}") for column in columns},
                         updated_at=sql_audit_now())
                parameters = [
                    {"_replacement_key": row["key"], "_replacement_locator": row["key_locator"],
                     "_replacement_expected_storage_revision": value.expected_storage_revision,
                     **{f"_identity_{column}": row[column] for column in identity_columns},
                     **{f"_replacement_{column}": row.get(column) for column in columns}}
                    for row, value in zip(rows, batch)
                ]
            else:
                cas_conditions = [and_(
                    _sql_rows._key_matches(table.c.key, row["key"]),
                    table.c.storage_revision == value.expected_storage_revision,
                    *self._record_identity_conditions(table, row),
                ) for row, value in zip(rows, batch)]
                updates = {
                    column: rows[0].get(column) if len(rows) == 1 else case(
                        {row["key"]: literal(row.get(column), type_=table.c[column].type)
                         for row in rows},
                        value=table.c.key,
                        else_=table.c[column],
                    )
                    for column in columns
                }
                statement = update(table).where(
                    table.c.store_key == self._store_key,
                    _sql_rows._keys_match(table.c.key, [row["key"] for row in rows]),
                    or_(*cas_conditions),
                ).values(**updates, updated_at=sql_audit_now())
            try:
                result = await self._execute(statement, parameters)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            statement_count += len(batch) if executemany else 1
            if result.rowcount != len(batch):
                error = AIError(ErrorCode.STORAGE_CONFLICT)
                # A single failed CAS has not changed any record and can be retried.
                if len(ordered) > 1 or result.rowcount != 0:
                    self._abort_mutation(error)
                # Only a failed conditional write needs source inspection. Do not
                # classify failure from a potentially stale transaction-local view.
                for value in batch:
                    self._record_cache.pop(value.record.key, None)
                current = await self.get_records(tuple(value.record.key for value in batch))
                for value in batch:
                    existing = current.get(value.record.key)
                    if existing is not None and existing.storage_revision == value.expected_storage_revision:
                        validate_record_replacement(existing, value.record)
                raise error
        for replacement in ordered:
            record = replacement.record
            previous = self._record_cache.get(record.key)
            if previous is not None and previous.storage_revision != replacement.expected_storage_revision:
                previous = None
            self._stage_native_record_owner(record, previous=previous)
        self._log_batch("replace_records", len(ordered), statement_count)
        for replacement in ordered:
            self._guarded_record_revisions[replacement.record.key] = replacement.record.storage_revision
            self._record_cache[replacement.record.key] = replacement.record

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
        protected = key in self._guarded_record_revisions
        # An unowned revision is available independently of the clock.
        # Should a concurrent holder change it, the CAS below must lose.
        now = (await self._context.run_statement(
            self._context.dialect.database_current_time(self._session)
        ) if current.lease_owner is not None else None)
        if not transition.matches(current, now):
            return None
        guarded = await self.guard_record(key, expected_storage_revision=expected_storage_revision)
        if guarded is None:
            return None
        try:
            if now is None and transition.operation == "guard_available":
                return guarded
            if now is None or not protected:
                # A new CAS may wait past expiry. For an unowned acquisition
                # the only sample needed is the one used for its fresh expiry.
                now = await self._context.run_statement(
                    self._context.dialect.database_current_time(self._session)
                )
            candidate = transition.apply(guarded, now)
            if candidate is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if transition.operation in ("guard", "guard_available"):
                return guarded
            if not await self.update_record_lease(
                key, expected_storage_revision=guarded.storage_revision,
                lease_owner=candidate.lease_owner, lease_fence=candidate.lease_fence,
                lease_expires_at=candidate.lease_expires_at,
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        except BaseException as error:
            self._abort_mutation(error)
            raise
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
        from sqlalchemy import update

        if (
            isinstance(expected_storage_revision, bool)
            or not isinstance(expected_storage_revision, int)
            or expected_storage_revision < 0
            or isinstance(lease_fence, bool)
            or not isinstance(lease_fence, int)
            or lease_fence < 0
        ):
            raise ValueError("record lease integer fields are invalid")
        if lease_expires_at is not None:
            if lease_expires_at.tzinfo is None:
                raise ValueError("record lease is invalid")
            lease_expires_at = lease_expires_at.astimezone(timezone.utc)
        if self._is_payload_key(key):
            if lease_owner is not None or lease_fence != 0 or lease_expires_at is not None:
                raise ValueError("immutable payload content cannot acquire a lease")
            current = await self.get_record(key)
            if current is None:
                return False
            return await self.replace_record(replace(current, storage_revision=expected_storage_revision + 1),
                                             expected_storage_revision=expected_storage_revision)
        table = self._table(record_owner_table(key, store_key=self._store_key))
        result = await self._execute(
            update(table)
            .where(
                table.c.store_key == self._store_key,
                _sql_rows._key_matches(table.c.key, validate_record_key(key)),
                table.c.storage_revision == expected_storage_revision,
            )
            .values(**record_owner_values(table.name, {
                "lease_owner": lease_owner, "lease_fence": lease_fence,
                "lease_expires_at": lease_expires_at,
                "storage_revision": expected_storage_revision + 1,
                "updated_at": sql_audit_now(),
            }))
        )
        if result.rowcount == 1:
            self._guarded_record_revisions[key] = expected_storage_revision + 1
            cached = self._record_cache.get(key)
            if cached is not None:
                self._record_cache[key] = replace(
                    cached,
                    lease_owner=lease_owner,
                    lease_fence=lease_fence,
                    lease_expires_at=lease_expires_at,
                    storage_revision=expected_storage_revision + 1,
                )
        return result.rowcount == 1

    async def delete_records(self, keys: Sequence[bytes]) -> None:
        """A failed batch requires a new transaction, even if its error is caught."""
        unique_keys = tuple(dict.fromkeys(keys))
        owners = tuple(dict.fromkeys(record_owner_table(record, store_key=self._store_key) for record in unique_keys))
        if len(owners) > 1:
            try:
                for owner in owners:
                    batch = tuple(record for record in unique_keys if record_owner_table(record, store_key=self._store_key) == owner)
                    await self.delete_records(batch)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            return
        if not unique_keys:
            return
        if owners == ("ai_messages",):
            await self._delete_payload_records(unique_keys)
            return
        from sqlalchemy import delete, tuple_, update

        table = self._table(owners[0])
        facts = self._table("ai_state_facts")
        deleted_keys: set[bytes] = set()
        statement_count = 0
        try:
            for offset in range(0, len(unique_keys), _RECORD_DELETE_BATCH_SIZE):
                current = await self.get_records(
                    unique_keys[offset : offset + _RECORD_DELETE_BATCH_SIZE]
                )
                if not current:
                    continue
                cas_conditions = tuple(
                    (validate_record_key(key), record.storage_revision)
                    for key, record in sorted(current.items())
                )
                record_keys = tuple(key for key, _revision in cas_conditions)
                # Win the existing owner CAS before retiring dependent facts.
                # Fact writers must advance this same revision before insertion.
                guarded = await self._execute(update(table).where(
                    table.c.store_key == self._store_key,
                    _sql_rows._keys_match(table.c.key, record_keys),
                    tuple_(table.c.key, table.c.storage_revision).in_(cas_conditions),
                ).values(storage_revision=table.c.storage_revision + 1, updated_at=sql_audit_now()))
                if guarded.rowcount != len(current):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                cas_conditions = tuple((key, revision + 1) for key, revision in cas_conditions)
                # Deleting the CAS-matched owners fences concurrent fact writers.
                result = await self._execute(
                    delete(table).where(
                        table.c.store_key == self._store_key,
                        _sql_rows._keys_match(table.c.key, record_keys),
                        tuple_(table.c.key, table.c.storage_revision).in_(cas_conditions),
                    )
                )
                if result.rowcount != len(current):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                await self._execute(
                    delete(facts).where(
                        facts.c.store_key == self._store_key,
                        _sql_rows._keys_match(facts.c.owner_key, record_keys),
                    )
                )
                for key in current:
                    self._stage_native_owner(record_owner_edge(key), (validate_record_key(key),), None)
                deleted_keys.update(current)
                statement_count += 2
        except BaseException as error:
            # A caught partial deletion must still abort the owning transaction.
            self._abort_mutation(error)
            raise
        self._deleted_records = self._deleted_records or bool(deleted_keys)
        for key in deleted_keys:
            self._guarded_record_revisions.pop(key, None)
            self._record_cache[key] = None
            self._sequence_cache.update({stream: 0 for stream in run_counter_streams(key, store_key=self._store_key)})
        self._log_batch("delete_records", len(deleted_keys), statement_count)

    async def _delete_payload_records(self, keys: Sequence[bytes]) -> None:
        from sqlalchemy import and_, delete, or_, update

        owner = self._payload_owner()
        table = owner.table
        facts = self._table("ai_state_facts")
        try:
            for offset in range(0, len(keys), _RECORD_DELETE_BATCH_SIZE):
                current = await self.get_records(keys[offset:offset + _RECORD_DELETE_BATCH_SIZE])
                if not current:
                    continue
                conditions = tuple((owner.condition(key), record.storage_revision)
                                   for key, record in sorted(current.items()))
                # Fence fact writers before removing either the owners or their facts.
                guarded = await self._execute(update(table).where(or_(
                    *(and_(condition, table.c.gc_revision == revision) for condition, revision in conditions)
                )).values(gc_revision=table.c.gc_revision + 1, updated_at=sql_audit_now()))
                if guarded.rowcount != len(current):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                await self._execute(delete(facts).where(
                    facts.c.store_key == self._store_key,
                    _sql_rows._keys_match(facts.c.owner_key, tuple(current)),
                ))
                deleted = await self._execute(delete(table).where(or_(
                    *(and_(condition, table.c.gc_revision == revision + 1) for condition, revision in conditions)
                )))
                if deleted.rowcount != len(current):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                self._deleted_records = True
                for key in current:
                    self._guarded_record_revisions.pop(key, None)
                    self._record_cache[key] = None
                    self._sequence_cache.update({stream: 0 for stream in run_counter_streams(key, store_key=self._store_key)})
        except BaseException as error:
            self._abort_mutation(error)
            raise

    async def delete_record(
        self, key: bytes, *, expected_storage_revision: int | None = None
    ) -> bool:
        if expected_storage_revision is not None and (
            isinstance(expected_storage_revision, bool)
            or not isinstance(expected_storage_revision, int)
            or expected_storage_revision < 0
        ):
            raise ValueError(
                "expected_storage_revision must be a non-negative integer or None"
            )
        from sqlalchemy import delete

        current = await self.get_record(key)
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
        if self._is_payload_key(key):
            try:
                facts = self._table("ai_state_facts")
                await self._execute(delete(facts).where(facts.c.store_key == self._store_key,
                                                       _sql_rows._key_matches(facts.c.owner_key, key)))
                if not await self._payload_owner().delete(key, guarded.storage_revision):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            except BaseException as error:
                self._abort_mutation(error)
                raise
            self._deleted_records = True
            self._guarded_record_revisions.pop(key, None)
            self._record_cache[key] = None
            self._sequence_cache.update({stream: 0 for stream in run_counter_streams(key, store_key=self._store_key)})
            return True
        table = self._table(record_owner_table(key, store_key=self._store_key))
        statement = delete(table).where(
            table.c.store_key == self._store_key,
            _sql_rows._key_matches(table.c.key, validate_record_key(key)),
            table.c.storage_revision == guarded.storage_revision,
        )
        children_changed = False
        try:
            children_changed = True
            await self._execute(
                delete(self._table("ai_state_facts")).where(
                    self._table("ai_state_facts").c.store_key == self._store_key,
                    _sql_rows._key_matches(self._table("ai_state_facts").c.owner_key, validate_record_key(key)),
                )
            )
            result = await self._execute(statement)
        except BaseException as error:
            if children_changed:
                self._abort_mutation(error)
            raise
        if result.rowcount != 1:
            self._abort_mutation(AIError(ErrorCode.STORAGE_CONFLICT))
        if result.rowcount == 1:
            self._stage_native_owner(record_owner_edge(key), (validate_record_key(key),), None)
            self._deleted_records = True
            self._guarded_record_revisions.pop(key, None)
            self._record_cache[key] = None
            self._sequence_cache.update({stream: 0 for stream in run_counter_streams(key, store_key=self._store_key)})
        return result.rowcount == 1

    async def list_records(self, query: RecordQuery) -> tuple[StoredRecord, ...]:
        statement = _sql_rows._record_query_statement(self._metadata, self._store_key, query,
                                            dialect=self._context.dialect.name)
        rows = (await self._execute(statement)).mappings().all()
        values = tuple(_sql_rows._record_from_row(row) for row in rows)
        if self._store_key == STATE_GROUP_ARCHIVE_KEY:
            extra = await self._payload_owner().scan(query=query, limit=query.limit)
            values = tuple(sorted((*values, *extra), key=lambda row: (row.sort_key, row.key)))
            if query.limit is not None:
                values = values[:query.limit]
        self._record_cache.update({value.key: value for value in values})
        return values

    async def scan_records(self) -> tuple[StoredRecord, ...]:
        from sqlalchemy import select

        table = record_owner_rows(self._metadata)
        rows = (
            await self._execute(
                select(table).where(table.c.store_key == self._store_key)
            )
        ).mappings().all()
        values = tuple(_sql_rows._record_from_row(row) for row in rows)
        if self._store_key == STATE_GROUP_ARCHIVE_KEY:
            values += await self._payload_owner().scan()
        return values

    async def scan_records_page(
        self,
        *,
        after: RecordScanCursor | None,
        limit: int,
    ) -> tuple[StoredRecord, ...]:
        from sqlalchemy import select

        _sql_rows._require_scan_limit(limit)

        table = record_owner_rows(self._metadata)
        statement = select(table).where(table.c.store_key == self._store_key)
        if after is not None:
            statement = statement.where(
                table.c.key > validate_record_key(after.key)
            )
        statement = statement.order_by(table.c.key).limit(limit)
        rows = (await self._execute(statement)).mappings().all()
        values = tuple(_sql_rows._record_from_row(row) for row in rows)
        if self._store_key == STATE_GROUP_ARCHIVE_KEY:
            extra = await self._payload_owner().scan(after=None if after is None else after.key, limit=limit)
            values = tuple(sorted((*values, *extra), key=lambda row: row.key)[:limit])
        self._record_cache.update({value.key: value for value in values})
        return values


    async def get_sequence(self, key: bytes) -> int:
        validate_stream_key(key)
        if key in self._sequence_cache:
            return self._sequence_cache[key]
        values = await self.get_sequences((key,))
        return values[key]

    async def get_sequences(self, keys: Sequence[bytes]) -> Mapping[bytes, int]:
        if not keys:
            return {}
        from sqlalchemy import select

        unique_keys = tuple(dict.fromkeys(validate_stream_key(key) for key in keys))
        missing = tuple(key for key in unique_keys if key not in self._sequence_cache)
        run_keys = tuple(key for key in missing if run_counter_address(key, store_key=self._store_key) is not None)
        if run_keys:
            self._sequence_cache.update(await self._read_run_sequences(run_keys))
        missing = tuple(key for key in missing if run_counter_address(key, store_key=self._store_key) is None)
        table = self._table("ai_state_counters")
        if missing:
            rows = (
                (
                    await self._execute(
                        select(table).where(
                            table.c.store_key == self._store_key,
                            _sql_rows._locator_column(table.c.stream_key).in_(tuple(_sql_rows._key_locator(key) for key in missing))
                        )
                    )
                )
                .mappings()
                .all()
            )
            if any(row["stream_key"] not in missing for row in rows):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "sequence_batch_stream_mismatch"},
                )
            for row in rows:
                _sql_rows._validate_locators(row, "stream_key")
            self._sequence_cache.update(
                {
                    _sql_rows._row_stream_key(row["stream_key"]): _row_nonnegative_int(row["value"])
                    for row in rows
                }
            )
            for key in missing:
                self._sequence_cache.setdefault(key, 0)
        return {key: self._sequence_cache[key] for key in unique_keys}

    async def _read_run_sequences(self, keys: Sequence[bytes]) -> Mapping[bytes, int]:
        from sqlalchemy import select
        table = self._table("ai_step_run_admissions")
        addresses = {key: run_counter_address(key, store_key=self._store_key) for key in keys}
        owner_keys = tuple(dict.fromkeys(address[0] for address in addresses.values() if address is not None))
        rows = []
        for offset in range(0, len(owner_keys), _RAW_KEY_BATCH_SIZE):
            batch = owner_keys[offset:offset + _RAW_KEY_BATCH_SIZE]
            rows.extend((await self._execute(select(table.c.key, table.c.key_locator, *(
                table.c[name] for name in RUN_COUNTER_COLUMNS
            )).where(table.c.store_key == self._store_key,
                     table.c.key_locator.in_(tuple(_sql_rows._key_locator(key) for key in batch))))).mappings())
        by_key = {}
        for row in rows:
            if row["key"] not in owner_keys:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "run_counter_owner_mismatch"},
                )
            _sql_rows._validate_locators(row, "key")
            by_key[row["key"]] = row
        result = {}
        for key, address in addresses.items():
            assert address is not None
            row = by_key.get(address[0])
            value = None if row is None else row[address[1]]
            result[key] = 0 if value is None else _row_nonnegative_int(value)
        return result

    async def _scan_run_sequences(self) -> Mapping[bytes, int]:
        from sqlalchemy import or_, select
        table = self._table("ai_step_run_admissions")
        rows = (await self._execute(select(table.c.key, table.c.key_locator, *(
            table.c[name] for name in RUN_COUNTER_COLUMNS
        )).where(table.c.store_key == self._store_key,
                 or_(*(table.c[name].is_not(None) for name in RUN_COUNTER_COLUMNS))))).mappings()
        result = {}
        for row in rows:
            _sql_rows._validate_locators(row, "key")
            streams = run_counter_streams(row["key"], store_key=self._store_key)
            if not streams:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "run_counter_stream_address_missing"},
                )
            for key, column in zip(streams, RUN_COUNTER_COLUMNS, strict=True):
                if row[column] is not None:
                    result[key] = _row_nonnegative_int(row[column])
        return result

    async def scan_sequences(self) -> Mapping[bytes, int]:
        from sqlalchemy import select
        table = self._table("ai_state_counters")
        rows = (await self._execute(select(table).where(table.c.store_key == self._store_key))).mappings()
        values = {}
        for row in rows:
            _sql_rows._row_store_key(row["store_key"])
            _sql_rows._validate_locators(row, "stream_key")
            key = _sql_rows._row_stream_key(row["stream_key"])
            if run_counter_address(key, store_key=self._store_key) is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "generic_counter_used_for_run_scan"},
                )
            values[key] = _row_nonnegative_int(row["value"])
        values.update(await self._scan_run_sequences())
        return dict(sorted(values.items()))

    async def scan_sequences_page(
        self, *, after: bytes | None, limit: int,
    ) -> Mapping[bytes, int]:
        from sqlalchemy import select
        _sql_rows._require_scan_limit(limit)
        if after is not None:
            validate_stream_key(after)
        table = self._table("ai_state_counters")
        query = select(table).where(table.c.store_key == self._store_key)
        if after is not None:
            query = query.where(table.c.stream_key > after)
        values = {}
        for row in (await self._execute(query.order_by(table.c.stream_key).limit(limit))).mappings():
            _sql_rows._validate_locators(row, "stream_key")
            key = _sql_rows._row_stream_key(row["stream_key"])
            if run_counter_address(key, store_key=self._store_key) is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "generic_counter_used_for_run_page"},
                )
            values[key] = _row_nonnegative_int(row["value"])
        table = self._table("ai_step_run_admissions")
        for index, column in enumerate(RUN_COUNTER_COLUMNS):
            bound = run_counter_page_start(after, column)
            if bound is None:
                continue
            query = select(table.c.key, table.c.key_locator, table.c[column]).where(
                table.c.store_key == self._store_key, table.c[column].is_not(None))
            start, inclusive = bound
            if start is not None:
                query = query.where(table.c.key >= start if inclusive else table.c.key > start)
            for row in (await self._execute(query.order_by(table.c.key).limit(limit))).mappings():
                _sql_rows._validate_locators(row, "key")
                streams = run_counter_streams(row["key"], store_key=self._store_key)
                if not streams or (after is not None and streams[index] <= after):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "sql", "reason": "run_counter_page_position_invalid"},
                    )
                values[streams[index]] = _row_nonnegative_int(row[column])
        return dict(sorted(values.items())[:limit])

    async def next_sequence(self, key: bytes) -> int:
        return await self.reserve_sequence(key, 1)

    async def reserve_sequence(self, key: bytes, count: int) -> int:
        return (await self.reserve_sequences({key: count}))[key]

    async def reserve_sequences(self, requests: Mapping[bytes, int]) -> Mapping[bytes, int]:
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 1
               for count in requests.values()):
            raise ValueError("sequence reservation count must be a positive integer")
        for key in requests:
            validate_stream_key(key)
        if not requests:
            return {}
        try:
            return await self._reserve_sequences(requests)
        except BaseException as error:
            self._abort_mutation(error)
            raise

    async def _reserve_sequences(self, requests: Mapping[bytes, int]) -> Mapping[bytes, int]:
        run_requests = {key: count for key, count in requests.items() if run_counter_address(key, store_key=self._store_key) is not None}
        if run_requests:
            from sqlalchemy import func, update
            table = self._table("ai_step_run_admissions")
            returning = self._context.dialect.name in {"sqlite", "postgresql"}
            owners: dict[bytes, dict[str, object]] = {}
            for key, count in run_requests.items():
                address = run_counter_address(key, store_key=self._store_key)
                assert address is not None
                owner, column = address
                owners.setdefault(owner, {})[column] = func.coalesce(table.c[column], 0) + count
            returned: dict[bytes, Mapping[str, object]] = {}
            for owner, values in sorted(owners.items()):
                statement = update(table).where(
                    table.c.store_key == self._store_key, _sql_rows._key_matches(table.c.key, owner),
                ).values(**values, updated_at=sql_audit_now())
                if returning:
                    changed = await self._execute(statement.returning(
                        table.c.key, table.c.key_locator, *(table.c[column] for column in values),
                    ))
                    row = changed.mappings().one_or_none()
                    matched = row is not None
                    if row is not None:
                        _sql_rows._validate_locators(row, "key")
                        if row["key"] != owner:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={"phase": "sql", "reason": "reserved_counter_owner_mismatch"},
                            )
                        returned[owner] = row
                else:
                    matched = (await self._execute(statement)).rowcount == 1
                if not matched:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            if returning:
                result = {}
                for key in run_requests:
                    owner, column = run_counter_address(key, store_key=self._store_key)
                    result[key] = _row_nonnegative_int(returned[owner][column])
            else:
                result = dict(await self._read_run_sequences(tuple(run_requests)))
            self._sequence_cache.update(result)
            ordinary = {key: count for key, count in requests.items() if key not in run_requests}
            if ordinary:
                result.update(await self._reserve_sequences(ordinary))
            return {key: result[key] for key in requests}
        table = self._table("ai_state_counters")
        if len(requests) == 1:
            key, count = next(iter(requests.items()))
            value = await self._context.run_statement(
                self._context.dialect.upsert_increment(
                    self._session,
                    table=table,
                    values={"store_key": self._store_key, "stream_key": validate_stream_key(key),
                            "stream_locator": _sql_rows._key_locator(key)},
                    column="value",
                    index_elements=("store_key", "stream_locator"),
                    identity_columns=("stream_key",),
                    step=count,
                )
            )
            result = {key: _row_nonnegative_int(value)}
            self._sequence_cache.update(result)
            return result
        rows = [
            {
                    "store_key": self._store_key,
                "stream_key": validate_stream_key(key),
                "stream_locator": _sql_rows._key_locator(key),
                "value": requests[key],
            }
            for key in sorted(requests)
        ]
        values = await self._context.run_statement(self._context.dialect.upsert_increment_many(
            self._session,
            table=table,
            rows=rows,
            column="value",
            index_elements=("store_key", "stream_locator"),
            identity_columns=("stream_key",),
            returning_key="stream_key",
        ))
        result = {
            _sql_rows._row_stream_key(key): _row_nonnegative_int(value)
            for key, value in values.items()
        }
        self._sequence_cache.update(result)
        return {key: result[key] for key in requests}

    async def advance_sequence(self, key: bytes, expected: int) -> int:
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
            raise ValueError("expected sequence must be a non-negative integer")
        from sqlalchemy import update

        address = run_counter_address(validate_stream_key(key), store_key=self._store_key)
        if address is not None:
            owner, column = address
            table = self._table("ai_step_run_admissions")
            result = await self._execute(update(table).where(
                table.c.store_key == self._store_key, _sql_rows._key_matches(table.c.key, owner),
                table.c[column] == expected,
            ).values({column: expected + 1, "updated_at": sql_audit_now()}))
            if result.rowcount != 1:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            self._sequence_cache[key] = expected + 1
            return expected + 1
        table = self._table("ai_state_counters")
        result = await self._execute(
            update(table)
            .where(
                table.c.store_key == self._store_key,
                _sql_rows._key_matches(table.c.stream_key, validate_stream_key(key)),
                table.c.value == expected,
            )
            .values(value=expected + 1, updated_at=sql_audit_now())
        )
        if result.rowcount != 1:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._sequence_cache[key] = expected + 1
        return expected + 1

    async def delete_sequence(self, key: bytes) -> None:
        await self.delete_sequences((key,))

    async def delete_sequences(self, keys: Sequence[bytes]) -> None:
        values = tuple(sorted(set(keys)))
        if not values:
            return
        from sqlalchemy import delete, update
        run_keys = tuple(key for key in values if run_counter_address(key, store_key=self._store_key) is not None)
        if run_keys:
            table = self._table("ai_step_run_admissions")
            owners: dict[bytes, dict[str, None]] = {}
            for key in run_keys:
                owner, column = run_counter_address(key, store_key=self._store_key)
                owners.setdefault(owner, {})[column] = None
            for owner, columns in sorted(owners.items()):
                await self._execute(update(table).where(
                    table.c.store_key == self._store_key, _sql_rows._key_matches(table.c.key, owner),
                ).values(**columns, updated_at=sql_audit_now()))
            self._sequence_cache.update({key: 0 for key in run_keys})
            values = tuple(key for key in values if key not in run_keys)
            if not values:
                return
        table = self._table("ai_state_counters")
        for offset in range(0, len(values), _RAW_KEY_BATCH_SIZE):
            batch = values[offset:offset + _RAW_KEY_BATCH_SIZE]
            await self._execute(delete(table).where(
                table.c.store_key == self._store_key,
                _sql_rows._keys_match(table.c.stream_key, tuple(validate_stream_key(key) for key in batch)),
            ))
        self._log_batch("delete_sequences", len(values), (len(values) + _RAW_KEY_BATCH_SIZE - 1) // _RAW_KEY_BATCH_SIZE)
        for key in values:
            self._sequence_cache[key] = 0

    async def insert_fact(self, fact: StoredFact) -> None:
        await self.insert_facts((fact,))

    async def insert_facts(self, facts: Sequence[StoredFact]) -> None:
        if not facts:
            return
        if any(
            fact.owner_key not in self._guarded_record_revisions for fact in facts
        ):
            raise RuntimeError("fact owner must be guarded in the current transaction")
        from sqlalchemy import insert

        await self._execute(
            insert(self._table("ai_state_facts")).values(
                [
                    {**_sql_rows._fact_values(fact), "store_key": self._store_key}
                    for fact in facts
                ]
            )
        )
        for fact in facts:
            self._stage_native_owner("fact", (validate_stream_key(fact.stream_key), fact.sequence), fact.data, state=fact.state, inserting=True)
        self._log_batch("insert_facts", len(facts), 1)

    async def get_facts(
        self, stream_key: bytes, sequences: Sequence[int],
    ) -> tuple[StoredFact, ...]:
        from sqlalchemy import select

        ordered = sorted(set(sequences))
        if not ordered:
            return ()
        table = self._table("ai_state_facts")
        facts: list[StoredFact] = []
        for offset in range(0, len(ordered), _FACT_READ_BATCH_SIZE):
            rows = (await self._execute(
                select(table).where(
                    table.c.store_key == self._store_key,
                    _sql_rows._key_matches(table.c.stream_key, validate_stream_key(stream_key)),
                    table.c.sequence.in_(ordered[offset:offset + _FACT_READ_BATCH_SIZE]),
                ).order_by(table.c.sequence)
            )).mappings().all()
            facts.extend(_sql_rows._fact_from_row(row) for row in rows)
        return tuple(facts)

    async def list_facts(self, query: FactQuery) -> tuple[StoredFact, ...]:
        from sqlalchemy import func, select

        table = self._table("ai_state_facts")
        conditions = [
            table.c.store_key == self._store_key,
            _sql_rows._key_matches(table.c.stream_key, validate_stream_key(query.stream_key)),
        ]
        if query.after_sequence is not None:
            conditions.append(table.c.sequence > query.after_sequence)
        if query.subject_id is not None:
            conditions.append(table.c.subject_id == query.subject_id.encode("utf-8"))
        if query.latest_per_subject:
            latest_sequences = (
                select(func.max(table.c.sequence))
                .where(*conditions)
                .group_by(table.c.subject_id)
            )
            statement = (
                select(table)
                .where(
                    table.c.store_key == self._store_key,
                    _sql_rows._key_matches(table.c.stream_key, validate_stream_key(query.stream_key)),
                    table.c.sequence.in_(latest_sequences),
                )
                .order_by(table.c.sequence)
            )
        else:
            if query.latest:
                statement = (
                    select(table).where(*conditions).order_by(table.c.sequence.desc())
                )
            else:
                statement = select(table).where(*conditions).order_by(table.c.sequence)
        if query.limit is not None:
            statement = statement.limit(1 if query.latest else query.limit)
        elif query.latest:
            statement = statement.limit(1)
        rows = (await self._execute(statement)).mappings().all()
        return tuple(_sql_rows._fact_from_row(row) for row in rows)

    async def scan_facts(self) -> tuple[StoredFact, ...]:
        from sqlalchemy import select

        table = self._table("ai_state_facts")
        rows = (
            await self._execute(
                select(table).where(table.c.store_key == self._store_key)
            )
        ).mappings().all()
        return tuple(_sql_rows._fact_from_row(row) for row in rows)

    async def scan_facts_page(
        self,
        *,
        after: FactScanCursor | None,
        limit: int,
    ) -> tuple[StoredFact, ...]:
        from sqlalchemy import select

        _sql_rows._require_scan_limit(limit)
        from sqlalchemy import and_, or_

        table = self._table("ai_state_facts")
        conditions = [table.c.store_key == self._store_key]
        if after is not None:
            conditions.append(
                or_(
                    table.c.stream_key > validate_stream_key(after.stream_key),
                    and_(
                        _sql_rows._key_matches(table.c.stream_key, validate_stream_key(after.stream_key)),
                        table.c.sequence > after.sequence,
                    ),
                )
            )
        page = (
            select(table.c.id)
            .where(*conditions)
            .order_by(table.c.stream_key, table.c.sequence)
            .limit(limit)
            .subquery()
        )
        # Raw-key archive ordering is not locator ordering. Keep large bodies
        # out of that sort and materialize only the selected page.
        statement = (
            select(table)
            .join(page, table.c.id == page.c.id)
            .order_by(table.c.stream_key, table.c.sequence)
        )
        rows = (await self._execute(statement)).mappings().all()
        return tuple(_sql_rows._fact_from_row(row) for row in rows)

    async def delete_fact_streams(self, owner_key: bytes) -> None:
        from sqlalchemy import delete

        if owner_key not in self._guarded_record_revisions:
            current = await self.get_record(owner_key)
            if current is not None and await self.guard_record_revision(
                owner_key, expected_storage_revision=current.storage_revision,
            ) is None:
                raise AIError(ErrorCode.STORAGE_CONFLICT)

        await self._execute(
            delete(self._table("ai_state_facts")).where(
                self._table("ai_state_facts").c.store_key == self._store_key,
                _sql_rows._key_matches(self._table("ai_state_facts").c.owner_key, validate_record_key(owner_key)),
            )
        )

    async def insert_operation(self, value: StoredOperation) -> None:
        from sqlalchemy import insert

        await self._execute(
            insert(self._table("ai_state_operations")).values(
                {**_sql_rows._operation_values(value), "store_key": self._store_key}
            )
        )
        self._stage_native_owner("operation", (value.key,), value.data, state=value.state, inserting=True)

    async def get_operation(self, key: bytes) -> StoredOperation | None:
        from sqlalchemy import select

        table = self._table("ai_state_operations")
        row = (
            (
                await self._execute(
                    select(table).where(
                        table.c.store_key == self._store_key,
                        _sql_rows._locator_column(table.c.operation_key) == _sql_rows._key_locator(key),
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is not None and row["operation_key"] != key:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "operation_lookup_key_mismatch"},
            )
        return None if row is None else _sql_rows._operation_from_row(row)

    async def get_operations(self, keys: Sequence[bytes]) -> Mapping[bytes, StoredOperation]:
        from sqlalchemy import select

        unique_keys = tuple(dict.fromkeys(keys))
        table = self._table("ai_state_operations")
        values: dict[bytes, StoredOperation] = {}
        # Bound bind parameters even for recovery pages at their maximum size.
        for offset in range(0, len(unique_keys), 128):
            batch = unique_keys[offset:offset + 128]
            rows = (await self._execute(select(table).where(
                table.c.store_key == self._store_key,
                _sql_rows._locator_column(table.c.operation_key).in_(tuple(_sql_rows._key_locator(key) for key in batch)),
            ))).mappings().all()
            if any(row["operation_key"] not in batch for row in rows):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "sql", "reason": "operation_batch_key_mismatch"},
                )
            values.update((row["operation_key"], _sql_rows._operation_from_row(row)) for row in rows)
        return values

    async def replace_operation(
        self, value: StoredOperation, *, expected_state: str
    ) -> bool:
        current = await self.get_operation(value.key)
        if current is None or current.state != expected_state:
            return False
        validate_operation_replacement(current, value)
        from sqlalchemy import update

        table = self._table("ai_state_operations")
        result = await self._execute(
            update(table)
            .where(
                table.c.store_key == self._store_key,
                _sql_rows._key_matches(table.c.operation_key, value.key),
                table.c.state == expected_state,
            )
            .values({**_sql_rows._operation_values(value), "updated_at": sql_audit_now()})
        )
        if result.rowcount == 1:
            self._stage_native_owner("operation", (value.key,), value.data, state=value.state)
        return result.rowcount == 1

    async def list_operations(
        self, query: OperationQuery
    ) -> tuple[StoredOperation, ...]:
        from sqlalchemy import select

        table = self._table("ai_state_operations")
        conditions = [table.c.store_key == self._store_key]
        if query.stream_key is not None:
            conditions.append(_sql_rows._key_matches(table.c.stream_key, validate_stream_key(query.stream_key)))
        if query.states is not None:
            conditions.append(table.c.state.in_(tuple(query.states)))
        if query.after_sequence is not None:
            conditions.append(table.c.sequence > query.after_sequence)
        if query.through_sequence is not None:
            conditions.append(table.c.sequence <= query.through_sequence)
        if query.compactable is not None:
            conditions.append(table.c.compactable == query.compactable)
        statement = (
            select(table)
            .where(*conditions)
            .order_by(table.c.sequence, table.c.operation_key)
        )
        if query.limit is not None:
            statement = statement.limit(query.limit)
        rows = (await self._execute(statement)).mappings().all()
        return tuple(_sql_rows._operation_from_row(row) for row in rows)

    async def scan_operations(self) -> tuple[StoredOperation, ...]:
        from sqlalchemy import select

        table = self._table("ai_state_operations")
        rows = (
            await self._execute(
                select(table).where(table.c.store_key == self._store_key)
            )
        ).mappings().all()
        return tuple(_sql_rows._operation_from_row(row) for row in rows)

    async def scan_operations_page(
        self,
        *,
        after: OperationScanCursor | None,
        limit: int,
    ) -> tuple[StoredOperation, ...]:
        from sqlalchemy import select

        _sql_rows._require_scan_limit(limit)

        table = self._table("ai_state_operations")
        page = select(table.c.id).where(table.c.store_key == self._store_key)
        if after is not None:
            page = page.where(table.c.operation_key > after.key)
        page = page.order_by(table.c.operation_key).limit(limit).subquery()
        statement = select(table).join(page, table.c.id == page.c.id).order_by(table.c.operation_key)
        rows = (await self._execute(statement)).mappings().all()
        return tuple(_sql_rows._operation_from_row(row) for row in rows)

    async def delete_operations(
        self, query: OperationQuery
    ) -> tuple[StoredOperation, ...]:
        values = await self.list_operations(query)
        from sqlalchemy import delete, update

        if values:
            table = self._table("ai_state_operations")
            for value in values:
                guarded = await self._execute(update(table).where(
                    table.c.store_key == self._store_key, _sql_rows._key_matches(table.c.operation_key, value.key),
                    table.c.state == value.state,
                ).values(state=value.state))
                if guarded.rowcount != 1:
                    error = AIError(ErrorCode.STORAGE_CONFLICT)
                    self._abort_mutation(error)
                    raise error
            for offset in range(0, len(values), _RAW_KEY_BATCH_SIZE):
                keys = tuple(value.key for value in values[offset:offset + _RAW_KEY_BATCH_SIZE])
                await self._execute(delete(table).where(
                    table.c.store_key == self._store_key, _sql_rows._keys_match(table.c.operation_key, keys),
                ))
        for value in values:
            self._stage_native_owner("operation", (value.key,), None)
        return values

    def _record_identity_conditions(
        self, table: "Table", values: Mapping[str, object],
    ) -> tuple["ColumnElement[bool]", ...]:
        from sqlalchemy import cast, type_coerce
        from sqlalchemy.dialects.mysql import BINARY

        conditions = []
        for name in ("scope_key", "parent_key", "subject_id", "kind", "sort_key"):
            if name not in table.c:
                continue
            column = table.c[name]
            # MySQL text equality may ignore case or trailing spaces even when
            # the in-memory identity contract distinguishes those values.
            if self._context.dialect.name == "mysql" and name == "kind":
                # SQL compares bytes; Python parameters remain text, not BLOBs.
                column = type_coerce(cast(column, BINARY), column.type)
            elif name == "sort_key":
                column = binary_sort_key(column)
            conditions.append(column.is_not_distinct_from(values[name]))
        return tuple(conditions)

    def _is_payload_key(self, key: bytes) -> bool:
        return record_owner_table(key, store_key=self._store_key) == "ai_messages"

    def _payload_owner(self):
        from ._step_payload_sql import StepPayloadSql
        return StepPayloadSql(_sql_rows._payload_table(self._metadata), self._execute, self._context, self._session)

    def _table(self, name: str) -> "Table":
        try:
            return self._metadata.tables[name]
        except KeyError as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "sql", "reason": "store_table_route_missing"},
            ) from error

    def _log_batch(self, operation: str, batch_size: int, statement_count: int) -> None:
        _logger.debug(
            "SQL batch executed: backend=%s operation=%s batch_size=%s statement_count=%s",
            self._context.dialect.name,
            operation,
            batch_size,
            statement_count,
        )

def _initial_turn_deadline(dialect: SQLiteDialect, duration: timedelta) -> "ColumnElement":
    """Build a server deadline on the already serialized admission INSERT."""
    from sqlalchemy import Interval, func, literal, literal_column

    if type(dialect) is MySQLDialect:
        return func.timestampadd(literal_column("MICROSECOND"), duration // timedelta(microseconds=1),
                                 dialect.read_snapshot_time_expression())
    if type(dialect) is PostgreSQLDialect:
        return func.clock_timestamp() + literal(duration, type_=Interval())
    if type(dialect) is SQLiteDialect:
        milliseconds = duration // timedelta(milliseconds=1)
        seconds, fraction = divmod(milliseconds, 1000)
        return func.strftime("%Y-%m-%d %H:%M:%f", "now", f"+{seconds}.{fraction:03d} seconds").concat("000")
    raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)


__all__ = ['_SqlTransaction', '_SqlTransactionClock']
