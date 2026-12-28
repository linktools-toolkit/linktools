#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable snapshot run-registration inventory and reference projections."""

import json
from collections.abc import Mapping
from dataclasses import replace

from pydantic import TypeAdapter
from pydantic_ai_harness.step_persistence import RunRecord

from ..errors import AIError, ErrorCode
from ..steps import native_store_locator
from ._native_run_reference import is_native_run_reference
from ._plan import PersistenceDomain
from ._run_registration import RunRegistrationReference
from ._step_backup import NativeStepBackup
from ._step_contracts import AgentRunRecord
from .codec import _decode_step_envelope, _encode_step_envelope
from .state import StoredRecord


_RUN_REGISTRATION_ADAPTER = TypeAdapter(RunRecord)


def encode_run_registration(run: RunRecord) -> dict[str, object]:
    return json.loads(_RUN_REGISTRATION_ADAPTER.dump_json(run))


def retain_run_registration(values: dict[str, RunRecord], run: RunRecord) -> None:
    previous = values.get(run.run_id)
    if previous is not None and previous != run:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "duplicate_run_registration_has_different_data"},
        )
    values[run.run_id] = run


def decode_run_registrations(raw: object) -> dict[str, RunRecord]:
    if not isinstance(raw, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "run_registrations_not_list"},
        )
    result = {}
    try:
        for value in raw:
            run = _RUN_REGISTRATION_ADAPTER.validate_python(value)
            if run.run_id in result or encode_run_registration(run) != value:
                raise ValueError("duplicate or noncanonical run registration")
            result[run.run_id] = run
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "run_registration_decode_failed"},
        ) from error
    return result


def run_registration_from_native_row(row: Mapping[str, object]) -> RunRecord:
    try:
        return _RUN_REGISTRATION_ADAPTER.validate_python(dict(row, metadata=json.loads(row["metadata"])))
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "native_run_row_decode_failed"},
        ) from error


def _trace_owned_run(record: StoredRecord) -> AgentRunRecord:
    run = _decode_step_envelope(record.data)
    if not isinstance(run, AgentRunRecord):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "registration_target_is_not_agent_run"},
        )
    return run


def snapshot_run_reference(record: StoredRecord, domain: PersistenceDomain) -> RunRegistrationReference | None:
    if record.kind != "agent_run":
        return None
    if domain is PersistenceDomain.TRACE and not is_native_run_reference(record.data):
        _trace_owned_run(record)
        return None
    return RunRegistrationReference.from_data(record.data)


def trace_run_id(record: StoredRecord) -> str:
    if is_native_run_reference(record.data):
        return RunRegistrationReference.from_data(record.data).run_id
    return _trace_owned_run(record).agent_run_id


def expand_run_reference(
    record: StoredRecord, runs: Mapping[str, RunRecord], domain: PersistenceDomain,
) -> StoredRecord:
    reference = snapshot_run_reference(record, domain)
    if reference is None:
        return record
    source = runs.get(reference.run_id)
    if source is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "referenced_run_registration_missing"},
        )
    return replace(record, data=_encode_step_envelope(reference.project(source)))


def encode_checkpoint_registration_refs(backup: NativeStepBackup, runs: Mapping[str, RunRecord]) -> dict[str, object]:
    result = backup.to_json()
    for row in backup.runs:
        if runs.get(row["run_id"]) != run_registration_from_native_row(row):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "storage_snapshot",
                    "reason": "checkpoint_run_differs_from_canonical_registration",
                },
            )
    result["run_refs"] = [{"run_id": row["run_id"], "managed_start_key": row["managed_start_key"]}
                          for row in result["runs"]]
    del result["runs"]
    return result


def decode_checkpoint_registration_refs(entry: Mapping[str, object], runs: Mapping[str, RunRecord]) -> NativeStepBackup:
    from ..steps import decode_native_store_key
    value = {key: item for key, item in entry.items() if key != "group_id"}
    identifiers = value.pop("run_refs", None)
    if ("runs" in value or not isinstance(identifiers, list)
            or any(not isinstance(item, Mapping) or set(item) != {"run_id", "managed_start_key"}
                   or not isinstance(item["run_id"], str) for item in identifiers)
            or len({item["run_id"] for item in identifiers}) != len(identifiers)):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "storage_snapshot", "reason": "checkpoint_run_registration_refs_invalid"},
        )
    try:
        store_key = decode_native_store_key(value["store_key"])
        rows = []
        for reference in identifiers:
            identity = reference["run_id"]
            row = encode_run_registration(runs[identity])
            row["managed_start_key"] = reference["managed_start_key"]
            row.update(store_key=value["store_key"], store_locator=native_store_locator(store_key),
                       started_at=runs[identity].started_at.isoformat(), metadata=json.dumps(row["metadata"]))
            rows.append(row)
        value["runs"] = rows
        return NativeStepBackup.from_json(value)
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "storage_snapshot",
                "reason": "checkpoint_run_registration_reference_restore_failed",
            },
        ) from error


__all__ = [
    "encode_run_registration",
    "retain_run_registration",
    "decode_run_registrations",
    "run_registration_from_native_row",
    "snapshot_run_reference",
    "trace_run_id",
    "expand_run_reference",
    "encode_checkpoint_registration_refs",
    "decode_checkpoint_registration_refs",
]
