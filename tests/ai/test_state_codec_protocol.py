#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen Runtime v1 persistence protocol fixtures."""

import json
from dataclasses import replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal

import pytest
from linktools.ai.steps import native_store_key
from linktools.ai.core import ExecutionStatus, BudgetUsage, IdempotencyStatus, OperationStatus, RunBudget, UsageMetrics
from linktools.ai.evaluation import CaseRef
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence._domain_codec import (
    _V1_ENUM_WIRE_TYPES,
    _V1_WIRE_TYPES,
    _CURRENT_CODEC,
    _decode_domain,
    _encode_persisted_domain,
)
from linktools.ai.persistence.codec import (
    _decode_step_envelope,
    _encode_step_envelope,
    CURRENT_DATA_VERSION,
    decode_domain,
    decode_envelope,
    decode_fact,
    decode_operation,
    decode_record,
    encode_domain,
    encode_operation,
    encode_record,
    parse_envelope,
    wire_type_id,
)
from linktools.ai.persistence.contracts import ContextProjection, ConversationCursor, IdempotencyTerminalUpdate, OperationTerminalUpdate, StoredAgentRunCheckpoint, TranscriptMessageRef, TranscriptHeadRecord, TranscriptOwnerDomain, HistoryQuality
from linktools.ai.persistence._step_contracts import AgentRunRecord, StepEvent
from linktools.ai.persistence.state import RECORD_KEY_MAX_BYTES, OPERATION_KEY_MAX_BYTES, record_key, validate_record_key, operation_key, parent_key, scope_key, state_store_key
from linktools.ai.task import TaskBindingContract
from linktools.ai.steps import NativeStepSource
from linktools.ai.persistence._message_root import NativeMessageRoot, NativeMessageSlice


def _fixture() -> dict[str, object]:
    path = Path(__file__).with_name("fixtures") / "runtime_state_v1_golden.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_current_wire_registry_matches_golden_manifest() -> None:
    fixture = _fixture()
    assert fixture["version"] == CURRENT_DATA_VERSION
    assert fixture["wire_type_ids"] == [wire_id for wire_id, _ in _V1_WIRE_TYPES]
    assert fixture["enum_wire_type_ids"] == [
        wire_id for wire_id, _ in _V1_ENUM_WIRE_TYPES
    ]
    assert len(fixture["wire_type_ids"]) == len(set(fixture["wire_type_ids"]))

    for wire_id, target in _V1_WIRE_TYPES:
        assert wire_type_id(target) == wire_id


@pytest.mark.parametrize("value", (
    NativeStepSource("a" * 32, native_store_key("b", "tenant")),
    NativeMessageSlice("c" * 64, 7, 2, 5),
    NativeMessageRoot("a" * 32, native_store_key("b", "tenant"), (NativeMessageSlice("c" * 64, 7, 2, 5),)),
))
def test_native_owner_wire_values_roundtrip(value: object) -> None:
    payload = _encode_persisted_domain(value)
    assert _decode_domain(payload, type(value), _CURRENT_CODEC, persisted=True) == value


def test_golden_current_envelopes_and_storage_primitives_decode() -> None:
    fixture = _fixture()
    envelopes = fixture["envelopes"]
    assert isinstance(envelopes, list)
    for value in envelopes:
        parsed = parse_envelope(value)
        assert parsed.version == CURRENT_DATA_VERSION
        assert decode_envelope(value) == parsed

    cursor_payload = envelopes[0]["value"]["payload"]
    cursor = decode_domain(cursor_payload, ConversationCursor)
    assert cursor == ConversationCursor("run", None, 0)

    state_payload = envelopes[1]["value"]["payload"]
    assert (
        decode_domain(state_payload, ExecutionStatus)
        is ExecutionStatus.STARTED
    )

    ref_payload = envelopes[2]["value"]["payload"]
    ref = decode_domain(ref_payload, TranscriptMessageRef)
    assert ref.owner_id == "run"
    assert ref.message_index == 0

    primitives = fixture["stored_primitives"]
    record = decode_record(primitives["record"])
    assert record.kind == "golden"
    assert record.scope_key == scope_key("namespace", "tenant", "execution", "golden", "owner", ("principal",))
    assert record.parent_key == parent_key("namespace", "tenant", "execution", "golden", "graph", ("graph",))
    assert record.storage_revision == primitives["record"]["storage_revision"]
    assert record.payload_bytes is None
    assert encode_record(record) == {**primitives["record"], "payload_bytes": None}
    assert decode_record(encode_record(record)) == record
    assert decode_fact(primitives["fact"]).sequence == 1
    assert decode_operation(primitives["operation"]).sequence == 1
    assert decode_operation(primitives["operation"]).key == operation_key("golden", "tenant", "conversation", "operation")


@pytest.mark.parametrize("wire_id,target", _V1_ENUM_WIRE_TYPES)
def test_registered_enum_wire_values_round_trip(
    wire_id: str, target: type[Enum],
) -> None:
    for member in target:
        payload = {"$enum": wire_id, "value": member.value}
        assert encode_domain(member) == payload
        assert decode_domain(payload, target) is member

    for raw, expected in (
        ("future-enum-value", ErrorCode.STORAGE_VERSION_UNSUPPORTED),
        ([], ErrorCode.STORAGE_INTEGRITY_ERROR),
    ):
        with pytest.raises(AIError) as raised:
            decode_domain({"$enum": wire_id, "value": raw}, target)
        assert raised.value.code is expected


@pytest.mark.parametrize("persisted", (False, True))
@pytest.mark.parametrize("update,expected", (
    (
        IdempotencyTerminalUpdate(
            "scope", "a" * 64, IdempotencyStatus.STARTED,
            IdempotencyStatus.COMPLETED, "b" * 64, None, None,
        ),
        {
            "scope": "scope", "idempotency_key": "a" * 64,
            "expected_status": {"$enum": "idempotency_status", "value": "STARTED"},
            "next_status": {"$enum": "idempotency_status", "value": "COMPLETED"},
            "request_digest": "b" * 64, "result_digest": None, "error_code": None,
        },
    ),
    (
        OperationTerminalUpdate(
            "operation", OperationStatus.RUNNING, OperationStatus.SUCCEEDED,
            "result", "c" * 64, None,
        ),
        {
            "operation_id": "operation",
            "expected_status": {"$enum": "operation_status", "value": "RUNNING"},
            "next_status": {"$enum": "operation_status", "value": "SUCCEEDED"},
            "result_ref": "result", "result_digest": "c" * 64, "error_code": None,
        },
    ),
))
def test_terminal_updates_preserve_plain_mapping_wire(
    update: IdempotencyTerminalUpdate | OperationTerminalUpdate,
    expected: dict[str, object],
    persisted: bool,
) -> None:
    encode = _encode_persisted_domain if persisted else encode_domain
    payload = encode(update)
    assert payload == expected
    assert _decode_domain(payload, type(update), _CURRENT_CODEC, persisted=persisted) == update
    assert _decode_domain(
        {**payload, "future_note": True}, type(update), _CURRENT_CODEC, persisted=persisted,
    ) == update
    for name in payload:
        with pytest.raises(AIError) as raised:
            _decode_domain(
                {key: value for key, value in payload.items() if key != name},
                type(update), _CURRENT_CODEC, persisted=persisted,
            )
        assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_task_binding_contract_uses_wire_version_and_behavior_reference() -> None:
    contract = TaskBindingContract(
        "example.task",
        3,
        "replay_safe",
        {"kind": "json"},
        None,
        2,
        0.5,
    )
    encoded = encode_domain(contract)
    fields = encoded["fields"]

    assert fields["version"] == 1
    assert fields["id"] == "example.task"
    assert fields["revision"] == 3
    assert "task_id" not in fields
    assert "task_revision" not in fields
    assert decode_domain(encoded, TaskBindingContract) == contract


@pytest.mark.parametrize("values,field_name", (
    ((ConversationCursor("first", None, 1), ConversationCursor("second", "history", 2)), "message_count"),
    ((CaseRef("dataset", "first", 1), CaseRef("dataset", "second", 2)), "revision"),
))
def test_repeated_domain_decodes_validate_each_payload(
    values: tuple[ConversationCursor, ConversationCursor] | tuple[CaseRef, CaseRef],
    field_name: str,
) -> None:
    for value in values:
        payload = encode_domain(value)
        assert decode_domain(payload, type(value)) == value
        malformed = {**payload, "fields": {**payload["fields"], field_name: True}}
        with pytest.raises(AIError) as raised:
            decode_domain(malformed, type(value))
        assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert decode_domain(payload, type(value)) == value


@pytest.mark.parametrize("target,value,wrong", (
    (str, "value", 1),
    (bool, True, 1),
    (int, 1, True),
    (float, 1.5, True),
))
def test_scalar_domain_values_preserve_declared_types(
    target: type, value: object, wrong: object,
) -> None:
    assert decode_domain(value, target) is value
    with pytest.raises(TypeError, match="scalar value has the wrong type"):
        decode_domain(wrong, target)
    with pytest.raises(AIError) as raised:
        decode_domain(None, target)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_float_domain_values_accept_integral_json_numbers() -> None:
    decoded = decode_domain(1, float)
    assert type(decoded) is float
    assert decoded == 1.0


@pytest.mark.parametrize("value", (float("nan"), float("inf"), -float("inf")))
def test_float_domain_values_reject_nonfinite_wire_values(value: float) -> None:
    with pytest.raises(AIError) as raised:
        decode_domain(value, float)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_scalar_domain_values_preserve_subclass_instances() -> None:
    class Text(str):
        pass

    class Integer(int):
        pass

    class Floating(float):
        pass

    for value, target in ((Text("value"), str), (Integer(1), int), (Floating(1.5), float)):
        assert decode_domain(value, target) is value


def test_scalar_domain_values_preserve_union_and_literal_types() -> None:
    assert decode_domain(None, int | None) is None
    assert decode_domain(True, int | bool) is True
    assert type(decode_domain(1, Literal[True] | int)) is int
    assert decode_domain(True, Literal[1] | bool) is True
    with pytest.raises(ValueError, match="literal value is invalid"):
        decode_domain(True, Literal[1])


def test_record_reader_ignores_additive_fields() -> None:
    value = dict(_fixture()["stored_primitives"]["record"])
    value["partition"] = "11" * 32
    value["lease"] = {**value["lease"], "future_note": {"source": "remote"}}
    assert decode_record(value) == decode_record(
        _fixture()["stored_primitives"]["record"]
    )


@pytest.mark.parametrize("value", (None, True, -1, "1"))
def test_record_reader_rejects_invalid_storage_revision(value: object) -> None:
    payload = dict(_fixture()["stored_primitives"]["record"])
    payload["storage_revision"] = value
    with pytest.raises(AIError) as raised:
        decode_record(payload)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_record_reader_requires_storage_revision() -> None:
    payload = dict(_fixture()["stored_primitives"]["record"])
    payload.pop("storage_revision")
    with pytest.raises(AIError) as raised:
        decode_record(payload)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_future_envelope_version_is_parseable_but_not_decoded_without_registry() -> None:
    future = {"v": CURRENT_DATA_VERSION + 1, "value": {"type": "future"}}
    assert parse_envelope(future).version == CURRENT_DATA_VERSION + 1
    with pytest.raises(AIError) as raised:
        decode_envelope(future)
    assert raised.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


def test_checkpoint_frontier_always_writes_pending_request_index() -> None:
    checkpoint = StoredAgentRunCheckpoint(
        "run",
        1,
        datetime(2026, 9, 20, tzinfo=timezone.utc),
        "complete",
        ContextProjection(()),
        0,
        True,
    )

    encoded = _encode_step_envelope(checkpoint)
    fields = encoded["value"]["payload"]["fields"]  # type: ignore[index]

    assert fields["pending_request_index"] is None
    assert _decode_step_envelope(encoded) == checkpoint


def test_checkpoint_frontier_preserves_pending_request_index() -> None:
    checkpoint = StoredAgentRunCheckpoint(
        "run",
        1,
        datetime(2026, 9, 20, tzinfo=timezone.utc),
        "complete",
        ContextProjection(()),
        0,
        True,
        3,
    )

    encoded = _encode_step_envelope(checkpoint)
    fields = encoded["value"]["payload"]["fields"]  # type: ignore[index]

    assert fields["pending_request_index"] == 3
    assert _decode_step_envelope(encoded) == checkpoint


def test_golden_step_event_uses_current_event_type_wire() -> None:
    event = StepEvent(
        "run",
        "AGENT_RUN_SUCCEEDED",
        1,
        timestamp=datetime(2026, 9, 20, tzinfo=timezone.utc),
    )
    encoded = _fixture()["step_event"]
    assert _encode_step_envelope(event) == encoded
    assert _decode_step_envelope(encoded) == event


@pytest.mark.parametrize("persisted", (False, True))
def test_nullable_wire_fields_use_declared_defaults(persisted: bool) -> None:
    head = TranscriptHeadRecord(TranscriptOwnerDomain.CONVERSATION, "history", 2, 1, HistoryQuality.COMPLETE)
    encode = _encode_persisted_domain if persisted else encode_domain
    payload = encode(head)
    del payload["fields"]["pending"]
    del payload["fields"]["pending_part_count"]
    assert _decode_domain(payload, TranscriptHeadRecord, _CURRENT_CODEC, persisted=persisted) == head


@pytest.mark.parametrize("value,field_name,expected", (
    (ConversationCursor("run", message_count=4), "message_count", ConversationCursor("run")),
    (UsageMetrics(input_tokens=19), "input_tokens", UsageMetrics()),
    (BudgetUsage("scope", RunBudget(), total_tokens=21), "total_tokens", BudgetUsage("scope", RunBudget())),
))
def test_constructor_defaults_define_omitted_wire_fields(value: object, field_name: str, expected: object) -> None:
    payload = _encode_persisted_domain(value)
    assert _decode_domain(payload, type(value), _CURRENT_CODEC, persisted=True) == value
    del payload["fields"][field_name]
    assert _decode_domain(payload, type(value), _CURRENT_CODEC, persisted=True) == expected


@pytest.mark.parametrize("field_name", (
    "owner_domain", "owner_id", "message_count", "chunk_count", "quality",
))
def test_transcript_head_still_requires_authoritative_fields(field_name: str) -> None:
    head = TranscriptHeadRecord(TranscriptOwnerDomain.CONVERSATION, "history", 2, 1, HistoryQuality.COMPLETE)
    payload = _encode_persisted_domain(head)
    del payload["fields"][field_name]
    with pytest.raises(AIError) as raised:
        _decode_domain(payload, TranscriptHeadRecord, _CURRENT_CODEC, persisted=True)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_nullable_domain_preserves_missing_field_diagnostics() -> None:
    payload = _encode_persisted_domain(ConversationCursor("private-run-id"))
    del payload["fields"]["agent_run_id"]
    with pytest.raises(AIError) as raised:
        _decode_domain(payload, ConversationCursor | None, _CURRENT_CODEC, persisted=True)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {
        "wire_type": wire_type_id(ConversationCursor), "missing_fields": ["agent_run_id"],
    }


@pytest.mark.parametrize("field_name,value", (
    ("pending", 0), ("pending", False),
    ("pending_part_count", None), ("pending_part_count", False),
    ("pending_part_count", "0"), ("pending_part_count", -1),
    ("pending_part_count", 1),
))
def test_explicit_transcript_defaults_are_validated(field_name: str, value: object) -> None:
    head = TranscriptHeadRecord(TranscriptOwnerDomain.CONVERSATION, "history", 2, 1, HistoryQuality.COMPLETE)
    payload = _encode_persisted_domain(head)
    payload["fields"][field_name] = value
    with pytest.raises(AIError) as raised:
        _decode_domain(payload, TranscriptHeadRecord, _CURRENT_CODEC, persisted=True)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("value,field_name", (
    (AgentRunRecord("run"), "started_at"),
    (StepEvent("run", "AGENT_RUN_STARTED", 0), "timestamp"),
    (AgentRunRecord("run"), "metadata"),
))
def test_domain_decode_uses_constructor_factories_for_missing_fields(
    value: AgentRunRecord | StepEvent, field_name: str,
) -> None:
    payload = _encode_persisted_domain(value)
    del payload["fields"][field_name]
    restored = _decode_domain(payload, type(value), _CURRENT_CODEC, persisted=True)
    assert restored.agent_run_id == value.agent_run_id
    if field_name == "metadata":
        assert restored.metadata == {}
    else:
        timestamp = restored.started_at if isinstance(restored, AgentRunRecord) else restored.timestamp
        assert isinstance(timestamp, datetime) and timestamp.utcoffset() is not None


@pytest.mark.parametrize("value", (None, True, -1, "0"))
def test_checkpoint_boundary_rejects_invalid_explicit_values(value: object) -> None:
    checkpoint = StoredAgentRunCheckpoint(
        "run", 1, datetime(2026, 9, 20, tzinfo=timezone.utc), "complete", ContextProjection(()), 2,
    )
    payload = _encode_persisted_domain(checkpoint)
    payload["fields"]["transcript_message_count"] = value
    with pytest.raises(AIError) as raised:
        _decode_domain(payload, StoredAgentRunCheckpoint, _CURRENT_CODEC, persisted=True)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("key", (b"x", b"x" * 32, b"x" * OPERATION_KEY_MAX_BYTES,
                                 operation_key("界" * 21 + "a", "é" * 32, "conversation", "界" * 42 + "ab")))
def test_operation_wire_roundtrips_bounded_binary_addresses(key: bytes) -> None:
    from linktools.ai.persistence.state import OperationScanCursor, StoredOperation
    value = StoredOperation(key, b"s" * 32, 1, "pending", True, {})
    assert decode_operation(encode_operation(value)) == value
    assert OperationScanCursor(key).key == key


@pytest.mark.parametrize("key", ("", "ab" * (OPERATION_KEY_MAX_BYTES + 1), "AB", "aa bb", "a", "zz"))
def test_operation_wire_rejects_noncanonical_or_unbounded_addresses(key: str) -> None:
    value = {**_fixture()["stored_primitives"]["operation"], "key": key}
    with pytest.raises(AIError) as error:
        decode_operation(value)
    assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("key", (b"", b"x" * (OPERATION_KEY_MAX_BYTES + 1), "not-bytes"))
def test_operation_primitives_reject_out_of_contract_addresses(key: object) -> None:
    from linktools.ai.persistence.state import OperationScanCursor, StoredOperation
    with pytest.raises(ValueError):
        StoredOperation(key, b"s" * 32, 1, "pending", False, {})
    with pytest.raises(ValueError):
        OperationScanCursor(key)


def test_record_tuple_is_injective_and_bounds_encoded_bytes() -> None:
    assert record_key("namespace", "tenant", "checkpoint", "tool_operation", ("a:b", "c")) != record_key("namespace", "tenant", "checkpoint", "tool_operation", ("a", "b:c"))
    assert record_key("namespace", "tenant", "checkpoint", "a", ("b", "c")) != record_key("namespace", "tenant", "checkpoint", "a", ("bc",))
    overhead = len(record_key("namespace", "tenant", "checkpoint", "r", ("x",))) - 1
    count, remainder = divmod(RECORD_KEY_MAX_BYTES - overhead, 3)
    maximum = "界" * count + "x" * remainder
    assert len(record_key("namespace", "tenant", "checkpoint", "r", (maximum,))) == RECORD_KEY_MAX_BYTES
    with pytest.raises(ValueError):
        record_key("namespace", "tenant", "checkpoint", "r", (maximum + "x",))
    with pytest.raises(ValueError):
        record_key("namespace", "tenant", "checkpoint", "r", ("x" * 65536,))
    operation_scope = ("n" * 64, "t" * 64, "conversation")
    operation_identity = "界" * 42 + "ab"
    address = operation_key(*operation_scope, operation_identity)
    assert len(address) == 163
    assert address == b"\x01" + state_store_key(*operation_scope) + b"\x00\x80" + operation_identity.encode("utf-8")


@pytest.mark.parametrize("key,kind", (
    (b"x", "golden"), (b"x" * 32, "golden"), (b"x" * RECORD_KEY_MAX_BYTES, "golden"),
    (record_key("namespace", "tenant", "checkpoint", "tool_operation", ("e\u0301",)), "tool_operation"),
))
def test_record_binary_address_roundtrips_without_repr_disclosure(key: bytes, kind: str) -> None:
    record = replace(decode_record(_fixture()["stored_primitives"]["record"]), key=key, kind=kind)
    wire = encode_record(record)
    assert wire["key"] == key.hex()
    assert decode_record(wire) == record
    assert "key=" not in repr(record)
    if kind == "tool_operation":
        with pytest.raises(ValueError, match="requires kind"):
            replace(record, kind="golden")
        with pytest.raises(AIError) as mismatch:
            decode_record({**wire, "kind": "golden"})
        assert mismatch.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("wire", ("", "AB", "aa ", "a", "gg", "aa" * (RECORD_KEY_MAX_BYTES + 1), 1))
def test_record_wire_rejects_noncanonical_or_oversized_addresses(wire: object) -> None:
    raw = dict(_fixture()["stored_primitives"]["record"])
    raw["key"] = wire
    with pytest.raises(AIError) as rejected:
        decode_record(raw)
    assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("key", (b"", b"x" * (RECORD_KEY_MAX_BYTES + 1), bytearray(b"x"), "x"))
def test_record_physical_address_rejects_invalid_bounds_and_types(key: object) -> None:
    with pytest.raises(ValueError):
        validate_record_key(key)


def test_decode_diagnostics_distinguish_envelope_and_declared_field() -> None:
    from linktools.ai.persistence.contracts import SessionTurnCommit

    with pytest.raises(AIError) as missing:
        decode_envelope({"v": CURRENT_DATA_VERSION})
    assert missing.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert missing.value.safe_details == {
        "phase": "persistence_decode",
        "reason": "required_fields_missing",
        "missing_schema_fields": ["value"],
    }

    encoded = encode_domain(SessionTurnCommit("session", 1, "execution", 0, 0))
    encoded["fields"]["turn_seq"] = "private-stored-value"
    with pytest.raises(AIError) as invalid:
        decode_domain(encoded, SessionTurnCommit)
    assert invalid.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert invalid.value.safe_details == {
        "phase": "persistence_decode",
        "reason": "field_value_invalid",
        "field": "turn_seq",
        "wire_type": "session_turn_commit",
    }
