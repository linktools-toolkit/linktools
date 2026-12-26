#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply a fully validated snapshot to an explicitly owned target scope."""

from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from .codec import (
    decode_envelope,
    execution_payload_slots,
    pending_operation_reference,
)
from ..core import JsonValue
from ..errors import AIError, ErrorCode
from ..steps import native_store_locator, NativeStepSource, rekey_native_step_sources
from ._step_backup import NativeStepBackup
from ..storage import ObjectRef, ObjectStore
from pydantic_ai_harness.step_persistence import RunRecord
from ._sql import SqlStateStore
from ._turn_snapshot import (
    GENERIC_TURN_SNAPSHOT_KINDS,
    TURN_SNAPSHOT_KINDS,
    decode_turn_snapshot,
)
from ._turn_sql_schema import RUNTIME_TURN_SCOPE, unoccupied_turn_route
from ._ordinary_snapshot import (
    rekey_ordinary_messages,
    restore_ordinary_snapshot,
)
from ._archive import ContentRecord
from ._message_root import NativeMessageRoot
from ._split_step_snapshot import PairedSplitTerminalRestore
from ._archive_closure import (
    ArchiveClosure,
    NativeMessageClosure,
    iter_native_message_roots, iter_native_event_references, rekey_native_event_references,
    rekey_native_message_roots,
    validate_native_message_content,
    iter_archive_content_refs,
    iter_archive_roots,
    rekey_archive_roots,
)
from .captures import (
    CAPTURE_RECORD_KINDS,
    capture_retention_value,
    map_capture_references,
)
from ._plan import PersistenceDomain
from .state import (
    StateStorageGroup,
    StateTransaction,
    SqlStateTransaction,
    StoredFact,
    StoredOperation,
    StoredRecord,
)
from .codec import (
    _decode_enveloped_domain,
    iter_runtime_object_refs,
)
from typing import TYPE_CHECKING
from ._turn_snapshot import require_turn_snapshot_partition

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession
    from .snapshots import SnapshotResources


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedSnapshotRestore:
    """Manifest facts admitted before the restore target may be opened."""

    namespace: str
    tenant_id: str
    archive_closures: Mapping[str, ArchiveClosure]
    archive_domains: Mapping[str, PersistenceDomain]
    decoded_by_identity: Mapping[tuple[str, str, str, int], tuple[PersistenceDomain, ObjectRef, ObjectRef]]
    decoded_domains: Mapping[PersistenceDomain, tuple[tuple[StoredRecord, ...], tuple[StoredFact, ...], tuple[StoredOperation, ...], Mapping[bytes, int]]]
    native_entries: Mapping[str, dict[str, object]]
    native_checkpoints: Mapping[str, NativeStepBackup]
    native_record_projections: Mapping[bytes, StoredRecord]
    native_fact_projections: Mapping[tuple[bytes, int], StoredFact]
    local_ordinary_roots: tuple[NativeMessageRoot, ...]
    ordinary_binding_archive: str | None
    ordinary_sessions: dict[str, list[dict[str, object]]] | None
    paired_split: PairedSplitTerminalRestore | None
    run_registrations: Mapping[str, RunRecord]
    waiting_checkpoint_group: str | None


async def apply_prepared_snapshot(
    prepared: PreparedSnapshotRestore, *, target: Path, object_store: ObjectStore,
    open_target: "Callable[[Path, str, str], AbstractAsyncContextManager[SnapshotResources]]",
) -> None:
    async with open_target(target, prepared.namespace, prepared.tenant_id) as resources:
        if prepared.ordinary_sessions is not None and (
            resources.namespace != prepared.namespace or resources.tenant_id != prepared.tenant_id or resources.read_only
            or not isinstance(resources.stores.get(PersistenceDomain.CONVERSATION), SqlStateStore)
        ):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        execution_store = resources.stores.get(PersistenceDomain.EXECUTION)
        conversation_store = resources.stores.get(PersistenceDomain.CONVERSATION)
        if prepared.waiting_checkpoint_group is not None:
            checkpoint_store = resources.stores.get(PersistenceDomain.CHECKPOINT)
            if (not isinstance(checkpoint_store, SqlStateStore)
                    or checkpoint_store.storage_group is not conversation_store.storage_group):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        if prepared.paired_split is not None:
            if not resources._paired_split_snapshot_ready:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Paired split Step restore is not active")
            checkpoint_store = resources.stores.get(PersistenceDomain.CHECKPOINT)
            if (not isinstance(execution_store, SqlStateStore) or not isinstance(checkpoint_store, SqlStateStore)
                    or execution_store.storage_group is not checkpoint_store.storage_group
                    or execution_store.storage_group is conversation_store.storage_group
                    or not {PersistenceDomain.EXECUTION, PersistenceDomain.CHECKPOINT,
                            PersistenceDomain.CONVERSATION}.issubset(prepared.decoded_domains)):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Split Step source and Conversation must retain their mapped stores")
            # Native refs seen in Trace/custom owners cannot remap this split
            # source into a third physical archive.
            source_group = execution_store.storage_group
            for domain, values in prepared.decoded_domains.items():
                if resources.stores[domain].storage_group is source_group:
                    continue
                records, facts, operations, _sequences = values
                for row in (*records, *facts, *operations):
                    if any(ref.group_id == prepared.paired_split.source_group
                           for ref in (*iter_native_message_roots(row.data), *iter_native_event_references(row.data))):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Split Step source cannot be copied to another archive")
        participants = (*resources.stores.values(), *(resources.capability_stores or {}).values())
        coowned = type(execution_store) is SqlStateStore and all(
            type(store) is SqlStateStore and store.storage_group is execution_store.storage_group
            for store in participants
        )
        split_sessions = any(
            record.kind == "turn_admission" and record.data.get("split_session") is True
            for record in prepared.decoded_domains.get(PersistenceDomain.EXECUTION, ((), (), (), ()))[0]
        )
        if split_sessions and (type(execution_store) is not SqlStateStore or coowned):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Split session occupancy requires independent storage participants")
        pending_references = any(pending_operation_reference(payload) is not None
            for record in prepared.decoded_domains.get(PersistenceDomain.EXECUTION, ((), (), (), ()))[0]
            if record.kind == "execution"
            for _, payload in execution_payload_slots(decode_envelope(record.data).value["payload"]))
        if pending_references:
            from .state import StateContentDependencies
            execution_store = resources.stores.get(PersistenceDomain.EXECUTION)
            checkpoint_store = resources.stores.get(PersistenceDomain.CHECKPOINT)
            if (execution_store is None or checkpoint_store is None
                    or execution_store.storage_group is not checkpoint_store.storage_group):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED,
                              "Execution and checkpoint must retain their shared transaction group")
            if execution_store is not checkpoint_store:
                if not isinstance(execution_store, StateContentDependencies):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED,
                                  "Split content owners require explicit dependency support")
                execution_store.bind_content_dependency(checkpoint_store)
        if prepared.run_registrations:
            if resources.run_registrations is None:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            for registration in prepared.run_registrations.values():
                await resources.run_registrations.publish(registration)
        if any(domain not in resources.object_stores and not source.key.startswith("v1/archive/")
               for domain, source, _ in prepared.decoded_by_identity.values()):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        for domain, source, content_ref in prepared.decoded_by_identity.values():
            if source.key.startswith("v1/archive/"):
                continue
            destination = resources.object_stores[domain]
            current = await destination.stat(source.key)
            if current is not None:
                if current.digest != source.digest or current.size != source.size:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
            else:
                await destination.put(
                    source.key,
                    object_store.open(content_ref.key),
                    expected_size=source.size,
                    expected_digest=source.digest,
                )

        restored_native_backups = {}
        domain_items = tuple(prepared.decoded_domains.items())
        split_source_restored = None
        if prepared.paired_split is not None:
            order = {PersistenceDomain.EXECUTION: 0, PersistenceDomain.CHECKPOINT: 1}
            domain_items = tuple(sorted(domain_items, key=lambda item: order.get(item[0], 2)))
        for domain, values in domain_items:
            records, facts, operations, sequences = values
            referenced_scopes = set()
            reference_values = tuple(capture_retention_value(value) if value.kind in CAPTURE_RECORD_KINDS else value.data
                                     for value in records) + tuple(value.data for value in (*facts, *operations))
            for value in reference_values:
                referenced_scopes.update(root.scope_id for root in iter_archive_roots(value))
                referenced_scopes.update(scope for scope, _, _ in iter_archive_content_refs(value))
            domain_native_roots = tuple(root for value in reference_values
                                        for root in iter_native_message_roots(value))
            if domain is PersistenceDomain.CONVERSATION:
                domain_native_roots += prepared.local_ordinary_roots
                if prepared.ordinary_binding_archive is not None:
                    referenced_scopes.add(prepared.ordinary_binding_archive)
            elif domain is PersistenceDomain.EXECUTION and prepared.paired_split is not None:
                domain_native_roots += prepared.paired_split.roots
            event_groups = {ref.group_id for value in reference_values for ref in iter_native_event_references(value)}
            domain_checkpoints = {
                key: backup for key, backup in prepared.native_checkpoints.items()
                if prepared.native_entries[key]["domain"] == domain.value or key in event_groups
                or (domain is PersistenceDomain.CONVERSATION and key == prepared.waiting_checkpoint_group)
            }
            domain_native_roots += tuple(root for group_id, backup in domain_checkpoints.items()
                                         for root in backup.message_roots(group_id))
            native_groups = {root.group_id for root in domain_native_roots} | set(domain_checkpoints)
            scope_mapping = {}
            archive_records: dict[bytes, StoredRecord] = {}
            archive_store = None
            if referenced_scopes or native_groups:
                group = resources.stores[domain].storage_group
                if not isinstance(group, StateStorageGroup):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                target_scope, archive_store = await group.open_archive(create=True)
                native_mapping = {source_group: target_scope for source_group in native_groups}
                for source_scope in referenced_scopes:
                    scope_mapping[source_scope] = target_scope
                    for record in prepared.archive_closures[source_scope].retained_records:
                        imported = record
                        if record.kind == "archive_content":
                            content = ContentRecord.from_record(record)
                            rewritten = {}
                            for reference in content.object_refs():
                                prefix = f"v1/archive/{source_scope}/"
                                if not reference.key.startswith(prefix):
                                    raise AIError(
                                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                                        safe_details={
                                            "phase": "storage_snapshot",
                                            "reason": "archive_content_has_wrong_key_prefix",
                                        },
                                    )
                                key = f"v1/archive/{target_scope}/" + reference.key[len(prefix):]
                                source_domain = prepared.archive_domains[source_scope]
                                content_ref = prepared.decoded_by_identity[(source_domain.value, reference.key, reference.digest, reference.size)][2]
                                destination = resources.archive_object_store(domain)
                                current = await destination.stat(key)
                                if current is None:
                                    await destination.put(key, object_store.open(content_ref.key),
                                                          expected_size=reference.size, expected_digest=reference.digest)
                                elif current.digest != reference.digest or current.size != reference.size:
                                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                                rewritten[reference] = ObjectRef(reference.store_id, key, reference.digest, reference.size)
                            if rewritten:
                                content = replace(content, payload=content.payload.map_object_refs(rewritten.__getitem__))
                                imported = replace(record, data=content.to_json())
                        previous = archive_records.get(imported.key)
                        if previous is not None and previous != imported:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "duplicate_imported_archive_owner_data_mismatch",
                                },
                            )
                        archive_records[imported.key] = imported
            native_rows = []
            for source_group in native_groups:
                entry = prepared.native_entries[source_group]
                domain_closure = NativeMessageClosure(entry["sequences"])
                for native_root in domain_native_roots:
                    if native_root.group_id == source_group:
                        domain_closure.mark(native_root.store_key, native_root.slices)
                message_rows = []
                for row in entry["messages"]:
                    if (row["store_key"], row["sha256"]) not in domain_closure.retained_messages:
                        continue
                    content = validate_native_message_content(row, group_id=source_group)
                    rewritten = {}
                    for reference in content.object_refs():
                        prefix = f"v1/archive/{source_group}/"
                        if not reference.key.startswith(prefix):
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "runtime_object_has_unexpected_key_prefix",
                                },
                            )
                        key = f"v1/archive/{target_scope}/" + reference.key[len(prefix):]
                        content_ref = prepared.decoded_by_identity[(entry["domain"], reference.key, reference.digest, reference.size)][2]
                        destination = resources.archive_object_store(domain)
                        await destination.put(key, object_store.open(content_ref.key),
                                              expected_size=reference.size, expected_digest=reference.digest)
                        rewritten[reference] = ObjectRef(reference.store_id, key, reference.digest, reference.size)
                    if rewritten:
                        content = replace(content, payload=content.payload.map_object_refs(rewritten.__getitem__))
                    message_rows.append({**row, **content.to_native_values()})
                sequence_rows = [row for row in entry["sequences"]
                                 if (row["store_key"], row["sha256"]) in domain_closure.retained_sequences]
                native_rows.append((sequence_rows, message_rows))
            # Native receipt projections keep their original file-owner
            # descriptors independently of the Step message's attachments.
            for raw_value in reference_values:
                for source_domain, reference in iter_runtime_object_refs(raw_value, default_domain=domain):
                    if not reference.key.startswith("v1/archive/"):
                        continue
                    parts = reference.key[len("v1/archive/"):].split("/", 1)
                    mapping = {**scope_mapping, **(native_mapping if native_groups else {})}
                    if len(parts) != 2 or parts[0] not in mapping:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "storage_snapshot",
                                "reason": "snapshot_archive_reference_has_no_destination_group",
                            },
                        )
                    key = f"v1/archive/{mapping[parts[0]]}/{parts[1]}"
                    content_ref = prepared.decoded_by_identity[(source_domain.value, reference.key, reference.digest, reference.size)][2]
                    destination = resources.archive_object_store(source_domain)
                    current = await destination.stat(key)
                    if current is None:
                        await destination.put(key, object_store.open(content_ref.key),
                                              expected_size=reference.size, expected_digest=reference.digest)
                    elif (current.digest, current.size) != (reference.digest, reference.size):
                        raise AIError(ErrorCode.STORAGE_CONFLICT)

            def rekey(value: JsonValue) -> JsonValue:
                return rekey_native_step_sources(
                    rekey_native_event_references(
                        rekey_native_message_roots(rekey_archive_roots(dict(value) if isinstance(value, Mapping) else value, scope_mapping),
                                                  {**scope_mapping, **(native_mapping if native_groups else {})}),
                        native_mapping if native_groups else {}),
                    native_mapping if native_groups else {})
            semantic_events = {(value.stream_key, value.sequence): value for value in facts if value.kind == "step_event"}
            if domain is PersistenceDomain.TRACE:
                records = tuple(prepared.native_record_projections.get(value.key, value) for value in records)
                facts = tuple(prepared.native_fact_projections.get((value.stream_key, value.sequence), value) for value in facts)
            records = tuple(map_capture_references(value, rekey) if value.kind in CAPTURE_RECORD_KINDS
                            else replace(value, data=rekey(value.data)) for value in records)
            facts = tuple(replace(value, data=rekey(value.data)) for value in facts)
            operations = tuple(replace(value, data=rekey(value.data)) for value in operations)

            native_restore = None
            if domain_checkpoints:
                resolver = resources.checkpoint_backup_source
                if resolver is None:
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                backup = next(iter(domain_checkpoints.values()))
                native_restore = await resolver(NativeStepSource(target_scope, backup.store_key))

            async def publish(transaction: StateTransaction) -> None:
                if archive_store is not None:
                    async def retain(archive_tx: StateTransaction) -> None:
                        existing = await archive_tx.get_records(tuple(archive_records))
                        missing = []
                        for key, record in archive_records.items():
                            if key not in existing:
                                missing.append(record)
                            elif existing[key].data != record.data or existing[key].kind != record.kind:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={
                                        "phase": "storage_snapshot",
                                        "reason": "retained_record_already_exists_with_different_data_or_kind",
                                    },
                                )
                        if missing:
                            await archive_tx.insert_records(missing)
                    await archive_store.mutate(retain)
                if native_rows:
                    store = resources.stores[domain]
                    if not isinstance(store, SqlStateStore) or not isinstance(transaction, SqlStateTransaction):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    await _insert_native_messages(transaction, store, native_rows)
                if domain_checkpoints:
                    from ._step_store import SqlStepStore
                    store = resources.stores[domain]
                    if not isinstance(store, SqlStateStore) or not isinstance(transaction, SqlStateTransaction):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    for backup in domain_checkpoints.values():
                        previous_backup = restored_native_backups.get((target_scope, backup.store_key))
                        if previous_backup is not None and previous_backup != backup:
                            raise AIError(
                                ErrorCode.STORAGE_INTEGRITY_ERROR,
                                safe_details={
                                    "phase": "storage_snapshot",
                                    "reason": "checkpoint_destination_receives_conflicting_backups",
                                },
                            )
                        if previous_backup is None:
                            await transaction.run_sql(store.context, lambda session: native_restore.restore_backup(session, backup))
                    if prepared.paired_split is not None and domain is PersistenceDomain.EXECUTION:
                        await transaction.run_sql(store.context, lambda session: prepared.paired_split.install_source(
                            session, store.storage_group.metadata.tables["ai_step_runs"], target_group=target_scope,
                        ))
                state_facts = facts
                store = resources.stores[domain]
                if domain is PersistenceDomain.TRACE and isinstance(store, SqlStateStore):
                    from ._trace_event_store import SqlTraceEventStore
                    from ._step_contracts import StepEvent
                    trace_events = SqlTraceEventStore(store, namespace=resources.namespace, tenant_id=resources.tenant_id)
                    rows = tuple(trace_events.row_values(value, _decode_enveloped_domain(
                        semantic_events[(value.stream_key, value.sequence)].data, StepEvent))
                        for value in facts if value.kind == "step_event")
                    await trace_events.restore(transaction, rows)
                    state_facts = tuple(value for value in facts if value.kind != "step_event")
                state_records = records
                if (domain is PersistenceDomain.EXECUTION and isinstance(store, SqlStateStore)
                        and any(row.kind in GENERIC_TURN_SNAPSHOT_KINDS
                                and row.data.get("scope") == RUNTIME_TURN_SCOPE for row in records)):
                    raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED, "Pre-release turn coordination snapshot layout")
                if domain is PersistenceDomain.EXECUTION and any(row.kind in TURN_SNAPSHOT_KINDS for row in records):
                    if not isinstance(store, SqlStateStore) or not isinstance(transaction, SqlStateTransaction):
                        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
                    require_turn_snapshot_partition(store, namespace=resources.namespace, tenant_id=resources.tenant_id)
                    receipts = decode_turn_snapshot(
                        records, namespace=resources.namespace, tenant_id=resources.tenant_id,
                    )
                    # Snapshot transfers ownership evidence, never a live producer.
                    expired_at = datetime(1970, 1, 1, tzinfo=timezone.utc)

                    async def restore_turn_rows(session) -> None:
                        from hashlib import sha256
                        from sqlalchemy import select, update
                        from ..storage import TurnScopeIdentity
                        from ._execution_authority import ExecutionAuthority
                        from ._turn_sql import turn_session_identity

                        metadata = store.storage_group.metadata
                        control = metadata.tables["ai_execution_records"]
                        scope = TurnScopeIdentity(resources.namespace, resources.tenant_id, RUNTIME_TURN_SCOPE)
                        for admission in receipts:
                            execution_id = admission["execution_id"].decode("utf-8")
                            address = turn_session_identity(admission["session_kind"], admission["session_key"])
                            token = admission["turn_token"]
                            expiry = admission["turn_expiry"]
                            if token is not None:
                                expiry = min(expiry, expired_at)
                            # The helper builds the same owner shell address;
                            # a parked/archived row is written with no token.
                            token_for_shell = admission["turn_receipt"]["receipt_id"] if token is None else token.decode("ascii")
                            authority = ExecutionAuthority(scope, execution_id, address, token_for_shell, admission["turn_fence"])
                            identity = (control.c.store_key == store.store_key, control.c.key == authority.key)
                            owner = (await session.execute(select(control.c.kind, control.c.turn_token, control.c.turn_receipt)
                                                           .where(*identity))).one_or_none()
                            unoccupied = unoccupied_turn_route(sha256(authority.key).hexdigest())
                            values = dict(
                                turn_slot_kind=admission["session_kind"], turn_slot_key=admission["session_key"],
                                turn_token=token, turn_fence=admission["turn_fence"], turn_expiry=expiry,
                                turn_revision=admission["turn_revision"],
                                turn_request_route=admission["turn_request_route"] or unoccupied,
                                turn_receipt=admission["turn_receipt"],
                                turn_occupied_route=admission["turn_occupied_route"] or unoccupied,
                            )
                            if owner is None and admission["owner_kind"] == "execution_shell":
                                await session.execute(control.insert().values(
                                    {**authority.shell_values(store_key=store.store_key, expiry=expiry), **values},
                                ))
                            elif (owner is not None and owner.kind == admission["owner_kind"]
                                  and owner.turn_token is None and owner.turn_receipt is None):
                                await session.execute(update(control).where(*identity).values(**values))
                            else:
                                raise AIError(
                                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                                    safe_details={
                                        "phase": "storage_snapshot",
                                        "reason": "restore_turn_slot_owner_missing_conflicting_or_claimed",
                                    },
                                )
                    state_records = tuple(row for row in records if row.kind not in TURN_SNAPSHOT_KINDS)
                else:
                    restore_turn_rows = None
                await _insert_snapshot_values(transaction, state_records, state_facts, operations, sequences)
                if restore_turn_rows is not None:
                    await transaction.run_sql(store.context, restore_turn_rows)
                if domain is PersistenceDomain.CONVERSATION and prepared.ordinary_sessions is not None:
                    ordinary_destinations = dict(native_mapping) if native_groups else {}
                    if prepared.paired_split is not None:
                        if split_source_restored is None:
                            raise AIError(
                                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                                safe_details={"phase": "snapshot_restore", "reason": "split_source_not_restored"},
                            )
                        ordinary_destinations[prepared.paired_split.source_group] = split_source_restored
                    await restore_ordinary_snapshot(
                        store, transaction, namespace=resources.namespace, tenant_id=resources.tenant_id,
                        rows=rekey_ordinary_messages(prepared.ordinary_sessions, ordinary_destinations),
                    )
                if domain is PersistenceDomain.TRACE and not isinstance(store, SqlStateStore):
                    from ._model_interaction_store import ModelInteractionStateStepArchive
                    from ._step_contracts import AgentRunRecord, StepEvent
                    trace = ModelInteractionStateStepArchive(
                        store, object_store=resources.object_stores[domain],
                        namespace=resources.namespace, tenant_id=resources.tenant_id,
                        runtime_domain=PersistenceDomain.TRACE,
                    )
                    by_run = {}
                    for fact in facts:
                        if fact.kind == "step_event":
                            event = _decode_enveloped_domain(fact.data, StepEvent)
                            by_run.setdefault(event.agent_run_id, []).append((fact.sequence, event))
                    for run_id, events in by_run.items():
                        await trace.index_history_events_in_transaction(transaction, AgentRunRecord(run_id), events)

            try:
                await resources.stores[domain].mutate(publish)
                restored_native_backups.update({(target_scope, backup.store_key): backup for backup in domain_checkpoints.values()})
                if prepared.paired_split is not None and domain is PersistenceDomain.EXECUTION:
                    split_source_restored = target_scope
            finally:
                if native_rows and isinstance(resources.stores[domain], SqlStateStore):
                    from ._step_store import SqlStepStore
                    SqlStepStore.invalidate_context(resources.stores[domain].context)


async def _insert_native_messages(
    transaction: SqlStateTransaction, store: SqlStateStore,
    entries: list[tuple[list[dict[str, object]], list[dict[str, object]]]],
) -> None:
    from ._step_schema import native_message_sql_tables

    tables = native_message_sql_tables()

    async def insert(session: "AsyncSession") -> None:
        for sequences, messages in entries:
            for name, rows in (("ai_messages", messages), ("ai_message_sequences", sequences)):
                table = tables[name]
                if not rows:
                    continue
                # Include the derived locator in the per-row portable bind budget.
                batch_size = min(128, 999 // (len(rows[0]) + 1))
                for start in range(0, len(rows), batch_size):
                    await store.context.run_statement(store.context.dialect.insert_immutable_many(
                        session, table=table,
                        rows=[dict(row, store_locator=native_store_locator(row["store_key"]))
                              for row in rows[start:start + batch_size]],
                        index_elements=("store_locator", "sha256"), conflict_column="id"))
            from ._native_content_index import index_nodes
            partitions = sorted({row["store_key"] for row in sequences})
            for partition in partitions:
                await index_nodes(store.context, session, partition,
                                  tuple(row for row in sequences if row["store_key"] == partition), partial_restore=True)
    await transaction.run_sql(store.context, insert)

async def _insert_snapshot_values(
    transaction: StateTransaction,
    records: tuple[StoredRecord, ...],
    facts: tuple[StoredFact, ...],
    operations: tuple[StoredOperation, ...],
    sequences: Mapping[bytes, int],
) -> None:
    await transaction.insert_records(records)
    await transaction.insert_facts(facts)
    for operation in operations:
        await transaction.insert_operation(operation)
    if sequences:
        restored = await transaction.reserve_sequences(sequences)
        if dict(restored) != dict(sequences):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "restored_sequence_high_water_mismatch"},
            )


__all__ = ["PreparedSnapshotRestore", "apply_prepared_snapshot"]
