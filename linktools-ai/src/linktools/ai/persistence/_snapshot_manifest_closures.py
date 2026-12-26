#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Decode manifest closure descriptors before any snapshot restore target is opened."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..errors import AIError, ErrorCode
from ._archive_closure import ArchiveClosure, NativeMessageClosure
from ._plan import PersistenceDomain
from ._snapshot import SnapshotLimits, decode_native_message_row, decode_native_sequence_row, validate_native_partition, validate_snapshot_native_rows
from ._snapshot_run_registration import decode_checkpoint_registration_refs
from .codec import decode_record

if TYPE_CHECKING:
    from pydantic_ai_harness.step_persistence import RunRecord
    from ._step_backup import NativeStepBackup


def decode_archive_closures(
    raw_archives: object, *, entry_count: int, limits: SnapshotLimits,
) -> tuple[dict[str, ArchiveClosure], dict[str, PersistenceDomain], int]:
    if not isinstance(raw_archives, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "archive_closures_not_list"},
        )
    archive_closures: dict[str, ArchiveClosure] = {}
    archive_domains: dict[str, PersistenceDomain] = {}
    for item in raw_archives:
        if not isinstance(item, dict) or set(item) != {"scope_id", "domain", "records"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "archive_closure_fields_invalid"},
            )
        scope, records = item["scope_id"], item["records"]
        if not isinstance(scope, str) or not scope or scope in archive_closures or not isinstance(records, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "archive_closure_scope_duplicate_or_fields_invalid",
                },
            )
        try:
            archive_domains[scope] = PersistenceDomain(item["domain"])
        except (ValueError, TypeError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "archive_closure_domain_invalid"},
            ) from error
        archive_closures[scope] = ArchiveClosure(scope, tuple(decode_record(record) for record in records))
        entry_count += len(records)
    if entry_count > limits.max_entries:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    return archive_closures, archive_domains, entry_count


def decode_native_message_closures(
    raw_native: object, *, entry_count: int, limits: SnapshotLimits,
) -> tuple[dict[str, NativeMessageClosure], dict[str, dict[str, object]], int]:
    if not isinstance(raw_native, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_message_groups_not_list"},
        )
    native_closures = {}
    native_entries = {}
    for entry in raw_native:
        if (not isinstance(entry, dict) or set(entry) != {"group_id", "domain", "sequences", "messages"}
                or not isinstance(entry["group_id"], str) or not entry["group_id"]
                or entry["group_id"] in native_entries
                or not isinstance(entry["sequences"], list) or not isinstance(entry["messages"], list)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_group_fields_invalid"},
            )
        try:
            PersistenceDomain(entry["domain"])
        except (ValueError, TypeError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_message_group_domain_invalid"},
            ) from error
        entry_count += len(entry["sequences"]) + len(entry["messages"])
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        validate_snapshot_native_rows(entry["sequences"], entry["messages"])
        entry = {**entry, "sequences": [decode_native_sequence_row(row) for row in entry["sequences"]],
                 "messages": [decode_native_message_row(row) for row in entry["messages"]]}
        native_closures[entry["group_id"]] = NativeMessageClosure(entry["sequences"])
        native_entries[entry["group_id"]] = entry
    return native_closures, native_entries, entry_count


def decode_native_checkpoint_closures(
    raw_checkpoints: object, *, native_entries: Mapping[str, object],
    native_closures: Mapping[str, NativeMessageClosure], run_registrations: "Mapping[str, RunRecord]",
    namespace: str, tenant_id: str, entry_count: int, limits: SnapshotLimits,
) -> "tuple[dict[str, NativeStepBackup], int]":
    if not isinstance(raw_checkpoints, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_groups_not_list"},
        )
    native_checkpoints = {}
    for entry in raw_checkpoints:
        if not isinstance(entry, dict) or not isinstance(entry.get("group_id"), str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_group_fields_invalid"},
            )
        group_id = entry["group_id"]
        if group_id in native_checkpoints or group_id not in native_entries:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "native_checkpoint_group_duplicate_or_without_message_group",
                },
            )
        from ._step_store import SqlStepStore
        try:
            backup = decode_checkpoint_registration_refs(entry, run_registrations)
            SqlStepStore.validate_backup(backup)
        except (TypeError, ValueError, KeyError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "storage_snapshot", "reason": "native_checkpoint_bundle_decode_failed"},
            ) from error
        validate_native_partition(backup.store_key, namespace, tenant_id)
        native_checkpoints[group_id] = backup
        entry_count += len(backup.runs) + len(backup.events) + len(backup.snapshots)
        if entry_count > limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        for message_root in backup.message_roots(group_id):
            native_closures[group_id].mark(message_root.store_key, message_root.slices)
    return native_checkpoints, entry_count


__all__ = ["decode_archive_closures", "decode_native_message_closures", "decode_native_checkpoint_closures"]
