#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline reclamation of native content after its snapshot roots retire."""

import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..errors import AIError, ErrorCode
from ..model.attachments import read_attachment_payload
from ..storage import ObjectRef
from ..steps import native_store_locator, validate_native_store_key
from ._archive_closure import (
    NativeMessageClosure, iter_native_message_roots, require_known_retention,
    validate_native_message_content,
)
from ._capability_marker import has_capability_partition_marker
from ._message_root import NativeMessageRoot
from ._payload import decode_payload_bytes
from .state import FactScanCursor, OperationScanCursor, RecordScanCursor, StateStorageGroup

if TYPE_CHECKING:
    from sqlalchemy import MetaData, Table
    from sqlalchemy.ext.asyncio import AsyncSession

    from ..storage import SqlStorageContext


@dataclass(frozen=True, slots=True)
class StepContentCleanupResult:
    """Confirmed native content counts; snapshot and replay identities remain."""

    deleted_sequences: int
    deleted_messages: int
    retained_sequences: int
    retained_messages: int


async def inspect_native_message_tables(
    context: "SqlStorageContext", expected: "MetaData", *, require_content: bool = False,
) -> tuple[str, ...]:
    """Resolve optional snapshot ownership without accepting broken native pairs.

    Read the physical schema, not just active routes: a checkpoint owner outside
    this adapter's selected domains must still contribute every retained root.
    Conversely, metadata-required tables cannot disappear silently.
    """
    from sqlalchemy import inspect

    names = ("ai_step_snapshots", "ai_message_sequences", "ai_messages")
    async with context.engine.connect() as connection:
        present = await connection.run_sync(
            lambda connection: tuple(inspect(connection).has_table(name) for name in names),
        )
    actual = {name for name, exists in zip(names, present) if exists}
    required = set(names).intersection(expected.tables)
    content = {"ai_message_sequences", "ai_messages"}
    if require_content:
        required.update(content)
    if actual == {"ai_messages"} and required.issubset(actual):
        # Typed archive payloads share the message relation without owning a
        # Native sequence tree. Never skip a Native or malformed partition.
        from ._step_schema import native_message_sql_tables
        table = native_message_sql_tables()["ai_messages"]
        async with context.sessions() as session:
            await context.dialect.begin_consistent_read(session)
            if await native_message_partitions(context, session, table):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_maintenance", "reason": "unexpected_native_message_partitions"},
                )
        return ()
    if (not required.issubset(actual)
            or bool(actual.intersection(content)) != content.issubset(actual)
            or "ai_step_snapshots" in actual and not content.issubset(actual)):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "step_maintenance", "reason": "native_message_tables_inconsistent"},
        )
    return tuple(name for name in names if name in actual)


async def native_message_partitions(
    context: "SqlStorageContext", session: "AsyncSession", table: "Table",
) -> tuple[bytes, ...]:
    """Inventory only Native tuples in the shared physical content relation.

    Step payload tuples belong to the logical archive adapter instead. Unknown
    or malformed partitions are corruption, not content to silently omit.
    """
    from sqlalchemy import select
    from ._step_payload_owner import payload_store_parts, payload_store_locator

    rows = await context.run_statement(session.execute(select(table.c.store_key, table.c.store_locator).distinct()))
    partitions = []
    for store_key, locator in rows:
        try:
            validate_native_store_key(store_key)
        except (TypeError, ValueError):
            payload_store_parts(store_key)
            if locator != payload_store_locator(store_key):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_maintenance", "reason": "payload_partition_locator_mismatch"},
                )
        else:
            if locator != native_store_locator(store_key):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_maintenance", "reason": "native_partition_locator_mismatch"},
                )
            partitions.append(store_key)
    return tuple(partitions)


async def scan_native_message_roots(group: "StateStorageGroup") -> tuple[NativeMessageRoot, ...]:
    """Scan all durable partitions under the caller's offline exclusion."""
    from .captures import CAPTURE_RECORD_KINDS, capture_retention_value

    roots: list[NativeMessageRoot] = []
    for store in await group.scan_stores():
        if await store.read(has_capability_partition_marker):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        cursor = None
        while True:
            page = await store.read(lambda tx: tx.scan_records_page(after=cursor, limit=1000))
            for row in page:
                projected = (None if row.kind == "archive_content" else
                             capture_retention_value(row) if row.kind in CAPTURE_RECORD_KINDS else row.data)
                require_known_retention(projected, state=row.state)
                roots.extend(iter_native_message_roots(projected))
            if len(page) < 1000:
                break
            cursor = RecordScanCursor(page[-1].kind, page[-1].key)
        cursor = None
        while True:
            page = await store.read(lambda tx: tx.scan_facts_page(after=cursor, limit=1000))
            for row in page:
                require_known_retention(row.data, state=row.state)
                roots.extend(iter_native_message_roots(row.data))
            if len(page) < 1000:
                break
            cursor = FactScanCursor(page[-1].stream_key, page[-1].sequence)
        cursor = None
        while True:
            page = await store.read(lambda tx: tx.scan_operations_page(after=cursor, limit=1000))
            for row in page:
                require_known_retention(row.data, state=row.state)
                roots.extend(iter_native_message_roots(row.data))
            if len(page) < 1000:
                break
            cursor = OperationScanCursor(page[-1].key)
    return tuple(roots)


def _canonical_checkpoint_scope(metadata: "MetaData", store_key: bytes):
    from ..steps import NATIVE_STORE_KEY_MAX_BYTES
    from ._record_key import decode_key_components
    from .state import state_store_key

    turns = metadata.tables.get("ai_session_turns")
    if turns is None:
        return None, None
    _, namespace, tenant_id = decode_key_components(store_key, NATIVE_STORE_KEY_MAX_BYTES)
    return turns, state_store_key(namespace, tenant_id, "regenerable-session")


def canonical_checkpoint_prune_guard(metadata: "MetaData", store_key: bytes, run_id: str):
    """Pause freezes the bounded retained set; the exact checkpoint remains readable."""
    from sqlalchemy import exists, true

    turns, scope = _canonical_checkpoint_scope(metadata, store_key)
    if turns is None:
        return true()
    return ~exists().where(
        turns.c.scope_key == scope, turns.c.turn_id == run_id.encode("utf-8"),
        turns.c.state.in_(("waiting", "ready")),
    )


async def _require_paused_checkpoints(
    session: "AsyncSession", metadata: "MetaData", snapshots: "Table | None", store_key: bytes,
) -> None:
    """Fail before the offline sweep if any exact persisted pause root was lost."""
    from sqlalchemy import false, select, tuple_
    from ..steps import encode_native_replay_key
    from ._session_turn_sql import CanonicalDeferredFrontier, SessionTurnKey

    turns, scope = _canonical_checkpoint_scope(metadata, store_key)
    if turns is None:
        return
    # Cross-database pauses are verified by their exact source pin below
    # when sweeping the source database; the target holds no local checkpoint.
    after = 0
    while True:
        rows = (await session.execute(select(
            turns.c.id, turns.c.session_key, turns.c.turn_id, turns.c.generation, turns.c.result_json,
        ).where(turns.c.scope_key == scope, turns.c.id > after,
                turns.c.state.in_(("waiting", "ready")),
                turns.c.split_source_receipt.is_(None)).order_by(turns.c.id).limit(128))).mappings().all()
        if not rows:
            return
        if snapshots is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_maintenance", "reason": "checkpoint_table_missing"},
            )
        expected = []
        for row in rows:
            key = SessionTurnKey(row["session_key"].decode("utf-8"), row["turn_id"].decode("utf-8"))
            frontier = CanonicalDeferredFrontier.from_json(key, row["generation"], row["result_json"])
            expected.append((key.turn_id, key.session_id, encode_native_replay_key(frontier.checkpoint_id)))
        snapshot_keys = tuple_(snapshots.c.run_id, snapshots.c.conversation_id, snapshots.c.idempotency_key)
        observed = (await session.execute(select(
            snapshots.c.run_id, snapshots.c.conversation_id, snapshots.c.idempotency_key,
        ).where(
            snapshots.c.store_locator == native_store_locator(store_key), snapshots.c.store_key == store_key,
            snapshots.c.pruned == false(), snapshot_keys.in_(expected),
        ))).all()
        if set(observed) != set(expected):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_maintenance", "reason": "checkpoint_owner_set_mismatch"},
            )
        if len(rows) < 128:
            return
        after = rows[-1]["id"]


async def purge_step_content(
    context: "SqlStorageContext", metadata: "MetaData", store_key: bytes, *,
    group: StateStorageGroup | None = None,
    read_object: Callable[[ObjectRef], Awaitable[bytes]] | None = None,
) -> StepContentCleanupResult:
    """Reclaim one offline namespace in one rollback-safe owner transaction.

    All retained owner references and canonical content are verified before
    deletion. Body reads are limited to batches of retained messages; identity
    metadata and owner roots still require a complete offline scan. This scan
    never runs in normal reads or writes.
    """
    from sqlalchemy import delete, inspect, select

    from ._sql import SqlStateStorageGroup
    from ._record_owner import RECORD_OWNER_TABLES

    if group is not None and (not isinstance(group, SqlStateStorageGroup)
                              or group.context.engine is not context.engine):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "step_maintenance", "reason": "storage_group_context_mismatch"},
        )
    if group is None:
        # An unbound adapter must not mistake a shared Runtime database for a
        # standalone StepStore and omit its durable cross-owner references.
        async with context.engine.connect() as connection:
            has_state = await connection.run_sync(lambda connection: any(
                inspect(connection).has_table(name)
                for name in (*RECORD_OWNER_TABLES, "ai_state_facts", "ai_state_operations")
            ))
        if has_state:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING,
                          "Shared native content cleanup requires its bound state group")
    group_id = None
    owner_roots = () if group is None else await scan_native_message_roots(group)
    if group is not None:
        opened = await group.open_archive()
        if opened is None or any(root.group_id != opened[0] for root in owner_roots):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_maintenance", "reason": "step_owner_route_mismatch"},
            )
        group_id = opened[0]

    tables = await inspect_native_message_tables(
        context, metadata if group is None else group.metadata, require_content=True,
    )
    snapshots = metadata.tables["ai_step_snapshots"] if "ai_step_snapshots" in tables else None
    sequences = metadata.tables["ai_message_sequences"]
    messages = metadata.tables["ai_messages"]

    locator = native_store_locator(store_key)

    ordinary_ranges = []
    if group is not None:
        from ._session_transcript import scan_ordinary_message_roots
        async for root in scan_ordinary_message_roots(group):
            if root.group_id != group_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            if root.store_key == store_key:
                ordinary_ranges.append(root.slices)

    async def mutate(session: "AsyncSession") -> StepContentCleanupResult:
        if group is not None:
            await _require_paused_checkpoints(session, group.metadata, snapshots, store_key)
        roots = [] if snapshots is None else (await session.execute(select(
            snapshots.c.store_key, snapshots.c.sequence_root, snapshots.c.messages, snapshots.c.pruned,
        ).where(snapshots.c.store_locator == locator, snapshots.c.store_key == store_key))).mappings().all()
        rows = (await session.execute(select(
            sequences.c.store_key, sequences.c.sha256, sequences.c.message_sha256, sequences.c.tree_count,
            sequences.c.left_sha256, sequences.c.right_sha256, sequences.c.next_sha256,
        ).where(sequences.c.store_locator == locator, sequences.c.store_key == store_key))).mappings().all()
        closure = NativeMessageClosure(rows)
        for ranges in ordinary_ranges:
            closure.mark(store_key, ranges)
        for snapshot in roots:
            closure.mark_snapshot(snapshot)
        # Cross-store handoffs are retained by their source run, not by
        # lease age or by scanning Conversation from this database.
        runs = metadata.tables["ai_step_runs"]
        has_runs = await session.run_sync(lambda sync: inspect(sync.connection()).has_table(runs.name))
        pins = () if not has_runs else (await session.execute(select(
            runs.c.run_id, runs.c.conversation_id, runs.c.turn_source_pin,
        ).where(runs.c.store_locator == locator, runs.c.store_key == store_key,
                runs.c.turn_source_phase.in_(("sealed", "published", "waiting", "ready", "resuming", "resume_hold"))))).mappings()
        from ._message_root import NativeMessageRoot
        from ..steps import encode_native_replay_key
        checkpoint_keys = []
        for pin in pins:
            try:
                data = pin["turn_source_pin"]
                if data["transcript"] is not None:
                    root = NativeMessageRoot.from_json(data["transcript"])
                    if root.group_id != group_id or root.store_key != store_key:
                        raise ValueError("split transcript pin belongs to another store")
                    closure.mark(store_key, root.slices)
                if data["checkpoint_id"] is not None:
                    checkpoint_keys.append((pin["run_id"], pin["conversation_id"],
                                            encode_native_replay_key(data["checkpoint_id"])))
            except (ValueError, KeyError, TypeError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_maintenance", "reason": "checkpoint_payload_invalid"},
                ) from error
        if checkpoint_keys:
            from sqlalchemy import tuple_

            if snapshots is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_maintenance", "reason": "checkpoint_table_missing"},
                )
            identity = (snapshots.c.run_id, snapshots.c.conversation_id, snapshots.c.idempotency_key)
            for offset in range(0, len(checkpoint_keys), 128):
                batch = checkpoint_keys[offset:offset + 128]
                retained = (await session.execute(select(*identity).where(
                    snapshots.c.store_locator == locator, snapshots.c.store_key == store_key,
                    snapshots.c.pruned.is_(False), tuple_(*identity).in_(batch),
                ))).all()
                if set(retained) != set(batch):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "step_maintenance", "reason": "retained_checkpoint_set_mismatch"},
                    )
        for root in owner_roots:
            if root.store_key == store_key:
                closure.mark(store_key, root.slices)
        # Candidate discovery reads identities only: orphan bodies may dominate
        # the namespace's bytes and are not needed to prove retained integrity.
        body_ids = set((await session.execute(select(messages.c.sha256).where(
            messages.c.store_locator == locator, messages.c.store_key == store_key,
        ))).scalars())
        retained_nodes = {identity for _, identity in closure.retained_sequences}
        retained_messages = {identity for _, identity in closure.retained_messages}
        if not retained_messages.issubset(body_ids):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_maintenance", "reason": "retained_message_body_missing"},
            )
        retained_ids = sorted(retained_messages)
        for offset in range(0, len(retained_ids), 128):
            batch = retained_ids[offset:offset + 128]
            body_rows = (await session.execute(select(
                messages.c.store_key, messages.c.sha256, messages.c.message,
                messages.c.compression, messages.c.raw_size, messages.c.payload_json,
            ).where(
                messages.c.store_locator == locator, messages.c.store_key == store_key, messages.c.sha256.in_(batch),
            ))).mappings().all()
            if {row["sha256"] for row in body_rows} != set(batch):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "step_maintenance", "reason": "message_body_batch_mismatch"},
                )
            for row in body_rows:
                content = validate_native_message_content(row, group_id=group_id)
                if content.payload is not None:
                    if read_object is None:
                        raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
                    encoded = await read_attachment_payload(content.payload, read_object=read_object)
                    if len(encoded) != content.payload.size or hashlib.sha256(encoded).hexdigest() != content.payload.digest:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "step_maintenance", "reason": "message_body_bytes_mismatch"},
                        )
                    decode_payload_bytes(encoded, codec=content.compression,
                                         raw_digest=content.raw_digest, raw_size=content.raw_size)
        unused_nodes = sorted({row["sha256"] for row in rows}.difference(retained_nodes))
        unused_messages = sorted(body_ids.difference(retained_messages))
        for table, identities in ((sequences, unused_nodes), (messages, unused_messages)):
            for offset in range(0, len(identities), 128):
                batch = identities[offset:offset + 128]
                removed = await session.execute(delete(table).where(
                    table.c.store_locator == locator, table.c.store_key == store_key, table.c.sha256.in_(batch),
                ))
                if removed.rowcount != len(batch):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
        return StepContentCleanupResult(
            len(unused_nodes), len(unused_messages), len(retained_nodes), len(retained_messages),
        )

    return await context.run_mutation(mutate, domain="steps.content_cleanup")


__all__ = ["StepContentCleanupResult", "scan_native_message_roots", "inspect_native_message_tables", "native_message_partitions"]
