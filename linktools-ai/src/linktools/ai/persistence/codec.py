#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Versioned persistence envelopes, record projections and payload references."""

from ._archive import (
    decode_archive_scope,
    validate_archive_content_identity,
    validate_archive_group_id,
)
from ._native_tool_error import NativeToolErrorReference
from ._message_root import (
    NativeUserInputReference,
    NativeTextReference,
    NativeToolResultReference,
    NativeToolArgumentsReference,
)
import base64
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import MISSING, dataclass, fields, replace
from ..execution import ExecutionMetadataRecord, ExecutionResultRecord, ExecutionRetentionRecord, ExecutionTimelineRecord, ExecutionView
from datetime import datetime
from typing import cast
from pydantic_ai.messages import ModelRequest, UserPromptPart
from ..spec import CapabilityRef
from ..core import validate_resource_id, validate_tool_operation_id
from ..agent import AgentBindingContract
from ..core import (
    ExecutionLineageKind,
    ExecutionStatus,
    JsonValue,
    ResourceKind,
    ResourceRef,
    ToolOperationStatus,
    canonical_json_bytes,
)
from ..errors import AIError, ErrorCode
from ..storage import ObjectRef, StoredPayload
from ..task import (
    TaskBindingContract,
    TaskNode,
)
from ..model.messages import decode_model_messages
from .contracts import (
    ExecutionRecord,
    ExecutionControlRecord,
    ModelInteractionRecord,
    PendingDeferredCall,
    PendingToolContinuation,
    ExecutionRecoveryDetail,
    RecoveryHandoffPhase,
    RecoveryTerminalHandoff,
    RecoveryTerminalOutcome,
    ResultRecord,
    RuntimePayloadRef,
    SessionTurnCommit,
    StoredAgentRunCheckpoint,
    StoredUserInput,
    ToolOperationRecord,
    ToolOperationMetadata,
    PendingOperationSource,
    ExecutionMembershipRecord,
    ExecutionAttachmentInput,
    ExecutionObservationRecord,
)
from ._plan import PersistenceDomain
from ._step_contracts import (
    AgentRunRecord,
    StepEvent,
)
from .state import (
    STREAM_KEY_MAX_BYTES,
    OPERATION_KEY_MAX_BYTES,
    validate_stream_key,
    RELATION_KEY_MAX_BYTES,
    validate_relation_key,
    validate_record_key,
    validate_parent_key,
    RECORD_KEY_MAX_BYTES,
    PARENT_KEY_MAX_BYTES,
    StoredFact,
    StoredOperation,
    StoredRecord,
    validate_sort_key,
)

from ._domain_codec import (
    CURRENT_DATA_VERSION,
    DataclassDecoder,
    DomainT,
    _CURRENT_CODEC,
    _VERSION_CODECS,
    _VersionCodec,
    _bool,
    _codec_wire_type_id,
    _dataclass_fields,
    _decode_dataclass_fields,
    _decode_domain,
    _decode_external,
    _decode_v1_stored_payload,
    _decode_v1_stored_user_input,
    _encode_domain,
    _encode_persisted_domain,
    _encode_v1_execution_record,
    _encode_v1_stored_user_input,
    _execution_terminal_fields,
    _integer,
    _optional_datetime,
    _optional_string,
    _require_required_keys,
    _string,
    _validate_dataclass_wrapper,
    decode_domain,
    decode_execution_terminal_details,
    encode_domain,
    wire_type_id,
)


@dataclass(frozen=True, slots=True)
class CanonicalEnvelope:
    version: int
    value: Mapping[str, JsonValue]


def encode_envelope(
    value: Mapping[str, JsonValue],
    *,
    version: int = CURRENT_DATA_VERSION,
) -> dict[str, JsonValue]:
    if version != CURRENT_DATA_VERSION:
        raise ValueError("only the frozen current data version may be written")
    if not isinstance(value, Mapping):
        raise TypeError("canonical data value must be a mapping")
    return {"v": version, "value": dict(value)}


def parse_envelope(value: Mapping[str, JsonValue]) -> CanonicalEnvelope:
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            "canonical data must be an object",
            safe_details={"phase": "persistence_envelope", "reason": "envelope_not_object"},
        )
    _require_required_keys(value, frozenset({"v", "value"}))
    version = value.get("v")
    payload = value.get("value")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            "canonical data version is invalid",
            safe_details={"phase": "persistence_envelope", "reason": "envelope_version_invalid"},
        )
    if not isinstance(payload, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            "canonical data value is invalid",
            safe_details={"phase": "persistence_envelope", "reason": "envelope_payload_not_object"},
        )
    return CanonicalEnvelope(version, dict(payload))


def decode_envelope(value: Mapping[str, JsonValue]) -> CanonicalEnvelope:
    envelope = parse_envelope(value)
    if envelope.version not in _VERSION_CODECS:
        raise AIError(
            ErrorCode.STORAGE_VERSION_UNSUPPORTED,
            safe_details={"phase": "persistence_envelope", "reason": "envelope_version_unsupported"},
        )
    if _VERSION_CODECS[envelope.version].version != envelope.version:
        raise AIError(
            ErrorCode.STORAGE_VERSION_UNSUPPORTED,
            safe_details={"phase": "persistence_envelope", "reason": "codec_version_mismatch"},
        )
    return envelope


def encode_record(record: StoredRecord) -> dict[str, JsonValue]:
    return {
        "key": record.key.hex(),
        "scope": None if record.scope_key is None else record.scope_key.hex(),
        "parent": None if record.parent_key is None else record.parent_key.hex(),
        "subject": record.subject_id,
        "kind": record.kind,
        "sort": base64.b64encode(record.sort_key).decode("ascii"),
        "state": record.state,
        "storage_revision": record.storage_revision,
        "lease": {
            "owner": record.lease_owner,
            "fence": record.lease_fence,
            "expires_at": None
            if record.lease_expires_at is None
            else record.lease_expires_at.isoformat(),
        },
        "data": dict(record.data),
        "payload_bytes": None if record.payload_bytes is None else base64.b64encode(record.payload_bytes).decode("ascii"),
    }


def _decode_record_sort(value: str) -> bytes:
    raw = base64.b64decode(value, validate=True)
    if base64.b64encode(raw).decode("ascii") != value:
        raise ValueError("record sort encoding is not canonical")
    return validate_sort_key(raw)


def decode_record(value: Mapping[str, JsonValue]) -> StoredRecord:
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "record_envelope_not_object"},
        )
    current_keys = frozenset(
        {
            "key",
            "scope",
            "parent",
            "subject",
            "kind",
            "sort",
            "state",
            "storage_revision",
            "lease",
            "data",
        }
    )
    _require_required_keys(value, current_keys)
    lease = value["lease"]
    if not isinstance(lease, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "record_lease_not_object"},
        )
    _require_required_keys(lease, frozenset({"owner", "fence", "expires_at"}))
    data = value["data"]
    if not isinstance(data, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "record_data_not_object"},
        )
    try:
        record = StoredRecord(
            _record_key_wire(_string(value, "key")),
            _optional_relation_key(value["scope"]),
            _optional_parent_key(value["parent"]),
            _string(value, "kind"),
            _decode_record_sort(_string(value, "sort")),
            _optional_string(value["state"]),
            _integer(value, "storage_revision"),
            _optional_string(lease["owner"]),
            _integer(lease, "fence"),
            _optional_datetime(lease["expires_at"]),
            dict(data),
            subject_id=_optional_string(value["subject"]),
            payload_bytes=None if value.get("payload_bytes") is None else base64.b64decode(value["payload_bytes"], validate=True),
        )
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "record_fields_invalid"},
        ) from error
    return record


def encode_fact(fact: StoredFact) -> dict[str, JsonValue]:
    return {
        "stream": fact.stream_key.hex(),
        "sequence": fact.sequence,
        "owner": fact.owner_key.hex(),
        "kind": fact.kind,
        "subject": fact.subject_id,
        "state": fact.state,
        "data": dict(fact.data),
    }


def decode_fact(value: Mapping[str, JsonValue]) -> StoredFact:
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "fact_envelope_not_object"},
        )
    _require_required_keys(
        value,
        frozenset(
            {"stream", "sequence", "owner", "kind", "subject", "state", "data"}
        ),
    )
    data = value["data"]
    if not isinstance(data, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "fact_data_not_object"},
        )
    try:
        return StoredFact(
            _stream_key_wire(_string(value, "stream")),
            _integer(value, "sequence"),
            _record_key_wire(_string(value, "owner")),
            _string(value, "kind"),
            _optional_string(value["subject"]),
            _optional_string(value["state"]),
            dict(data),
        )
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "fact_fields_invalid"},
        ) from error


def encode_operation(operation: StoredOperation) -> dict[str, JsonValue]:
    return {
        "key": operation.key.hex(),
        "stream": operation.stream_key.hex(),
        "sequence": operation.sequence,
        "state": operation.state,
        "compactable": operation.compactable,
        "data": dict(operation.data),
    }


def decode_operation(value: Mapping[str, JsonValue]) -> StoredOperation:
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "operation_envelope_not_object"},
        )
    _require_required_keys(
        value,
        frozenset({"key", "stream", "sequence", "state", "compactable", "data"}),
    )
    data = value["data"]
    if not isinstance(data, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "operation_data_not_object"},
        )
    try:
        return StoredOperation(
            _operation_key_wire(_string(value, "key")),
            _stream_key_wire(_string(value, "stream")),
            _integer(value, "sequence"),
            _string(value, "state"),
            _bool(value, "compactable"),
            dict(data),
        )
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "operation_fields_invalid"},
        ) from error


def _execution_projection_fields(value: Mapping[str, JsonValue]) -> tuple[Mapping[str, JsonValue], _VersionCodec]:
    envelope = decode_envelope(value)
    codec = _VERSION_CODECS.get(envelope.version)
    if codec is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    payload = envelope.value.get("payload")
    if (envelope.value.get("type") != "execution_record" or not isinstance(payload, Mapping)
            or payload.get("$dataclass") != "execution_record"):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_projection_discriminator_invalid"},
        )
    _require_required_keys(payload, frozenset({"$dataclass", "schema", "fields"}))
    if type(payload["schema"]) is not int or payload["schema"] != envelope.version:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    source = payload["fields"]
    if not isinstance(source, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_projection_fields_not_object"},
        )
    return source, codec


def _execution_projection_field(source: Mapping[str, JsonValue], name: str, codec: _VersionCodec) -> object:
    if name in EXECUTION_POLICY_FIELDS and "runtime_policy" in source:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "runtime_policy_in_projection_not_expanded"},
        )
    if name in {"safe_error_details", "error_diagnostics"}:
        source = _execution_terminal_fields(source, codec, persisted=True)
    target, _init = _dataclass_fields(ExecutionRecord)[name]
    if name in source:
        try:
            return _decode_domain(source[name], target, codec, persisted=True)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "execution_projection_field_decode_failed"},
            ) from error
    declaration = next(field for field in fields(ExecutionRecord) if field.name == name)
    if declaration.default is not MISSING:
        return declaration.default
    if declaration.default_factory is not MISSING:
        return declaration.default_factory()
    raise AIError(
        ErrorCode.STORAGE_INTEGRITY_ERROR,
        safe_details={"phase": "persistence_codec", "reason": "required_execution_projection_field_missing"},
    )


def execution_prepared_handoff_candidate(value: Mapping[str, JsonValue]) -> bool:
    """Read a candidate marker only; selected domain rows still decode strictly."""
    marker: object = value
    for part in ("value", "payload", "fields", "recovery", "fields", "handoff_phase", "value"):
        if not isinstance(marker, Mapping):
            return False
        marker = marker.get(part)
    return marker == RecoveryHandoffPhase.PREPARED.value


def execution_prepared_handoff(value: Mapping[str, JsonValue]) -> bool:
    """Read canonical handoff control without resolving immutable content owners."""
    source, codec = _execution_projection_fields(value)
    return _execution_prepared_handoff_fields(source, codec)


def _execution_prepared_handoff_fields(source: Mapping[str, JsonValue], codec: _VersionCodec) -> bool:
    try:
        recovery = source.get("recovery")
        handoff = False
        if recovery is not None:
            _wire_id, raw = _validate_dataclass_wrapper(
                recovery, ExecutionRecoveryDetail, codec, persisted=True,
            )
            declaration = next(field for field in fields(ExecutionRecoveryDetail) if field.name == "handoff_phase")
            phase = (_decode_domain(raw["handoff_phase"], RecoveryHandoffPhase, codec, persisted=True)
                     if "handoff_phase" in raw else declaration.default)
            terminal = raw.get("terminal_handoff")
            pending = raw.get("pending_tools")
            if ((phase is RecoveryHandoffPhase.NONE and terminal is not None)
                    or (phase is RecoveryHandoffPhase.PREPARED and terminal is None)
                    or (phase is not RecoveryHandoffPhase.NONE and pending is not None)):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "prepared_handoff_phase_or_terminal_inconsistent",
                    },
                )
            handoff = phase is RecoveryHandoffPhase.PREPARED
        return handoff
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "prepared_handoff_fields_invalid"},
        ) from error


def decode_execution_retention(value: Mapping[str, JsonValue]) -> ExecutionRetentionRecord:
    """Read only closure authority; immutable content remains opaque."""
    source, codec = _execution_projection_fields(value)
    try:
        handoff = _execution_prepared_handoff_fields(source, codec)
        result = ExecutionRetentionRecord(**{
            field.name: _execution_projection_field(source, field.name, codec)
            for field in fields(ExecutionRetentionRecord) if field.name != "recovery_handoff"
        }, recovery_handoff=handoff)
        if result.revision < 0 or not result.execution_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "execution_retention_identity_or_revision_invalid",
                },
            )
        return result
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_retention_projection_decode_failed"},
        ) from error


def decode_execution_result(value: Mapping[str, JsonValue], *, codec: _VersionCodec | None = None) -> ExecutionResultRecord:
    """Decode result fields using the canonical owner's omission semantics."""
    source, stored_codec = _execution_projection_fields(value)
    try:
        return ExecutionResultRecord(**{
            field.name: _execution_projection_field(source, field.name, codec or stored_codec)
            for field in fields(ExecutionResultRecord)
        })
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_result_projection_decode_failed"},
        ) from error


def decode_tool_operation_metadata(value: Mapping[str, JsonValue]) -> ToolOperationMetadata:
    """Decode the effect fields needed by history, not its receipt payloads."""
    envelope = decode_envelope(value)
    codec = _VERSION_CODECS.get(envelope.version)
    if codec is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    try:
        payload = envelope.value["payload"]
        if (envelope.value["type"] != "tool_operation" or payload["$dataclass"] != "tool_operation"
                or type(payload["schema"]) is not int or payload["schema"] != envelope.version):
            raise ValueError("invalid tool operation projection")
        fields = payload["fields"]
        try:
            operation_id = validate_tool_operation_id(fields["tool_operation_id"])
        except AIError as error:
            raise ValueError("invalid tool operation identity") from error
        identities = (operation_id, validate_resource_id(fields["execution_id"]),
                      validate_resource_id(fields["tool_call_id"]))
        status = _decode_domain(fields["status"], ToolOperationStatus, codec, persisted=True)
        return ToolOperationMetadata(*identities, status)
    except (ValueError, TypeError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "tool_operation_metadata_decode_failed"},
        ) from error


def decode_execution_observation(value: Mapping[str, JsonValue]) -> ExecutionObservationRecord:
    """Decode only the current owner fields used by model observations."""
    source, codec = _execution_projection_fields(value)
    names = ("execution_id", "agent_run_seq", "durable_trace", "status")
    values = {name: _execution_projection_field(source, name, codec) for name in names}
    try:
        validate_resource_id(values["execution_id"])
        if values["agent_run_seq"] < 0:
            raise ValueError("invalid agent run sequence")
        return ExecutionObservationRecord(**values)
    except (AIError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_observation_projection_decode_failed"},
        ) from error


def decode_execution_attachment_input(
    value: Mapping[str, JsonValue], payloads: Mapping,
) -> ExecutionAttachmentInput:
    """Read accepted input and its execution kind without restoring result content."""
    source, codec = _execution_projection_fields(value)
    observation = decode_execution_observation(value)
    binding = _execution_projection_field(source, "binding", codec)
    user_input = _execution_projection_field(source, "stored_user_input", _execution_payload_codec(codec, payloads))
    if not isinstance(user_input, StoredUserInput):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_attachment_input_type_invalid"},
        )
    return ExecutionAttachmentInput(observation, isinstance(binding, TaskBindingContract), user_input)


def decode_execution_membership(value: Mapping[str, JsonValue]) -> ExecutionMembershipRecord:
    """Validate only the current facts used to authorize cached presentation."""
    source, codec = _execution_projection_fields(value)
    names = ("execution_id", "session_id", "parent_execution_id", "principal_id", "principal_kind",
             "status", "created_at", "completed_at")
    values = {name: _execution_projection_field(source, name, codec) for name in names}
    try:
        for name in ("execution_id", "session_id", "parent_execution_id"):
            if values[name] is not None:
                validate_resource_id(values[name])
        if (not values["principal_id"] or not values["principal_kind"]
                or values["created_at"].tzinfo is None
                or values["completed_at"] is not None and values["completed_at"].tzinfo is None):
            raise ValueError("invalid execution membership")
        return ExecutionMembershipRecord(**values)
    except (AIError, TypeError, ValueError, AttributeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_membership_projection_decode_failed"},
        ) from error


def decode_execution_header(value: Mapping[str, JsonValue], *, tenant_id: str) -> ResourceRef:
    """Decode the execution's authorization identity without loading content."""
    source, codec = _execution_projection_fields(value)
    identity = _execution_projection_field(source, "execution_id", codec)
    if not isinstance(identity, str) or not identity:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_header_id_missing_or_invalid"},
        )
    try:
        return ResourceRef(ResourceKind.EXECUTION, identity, tenant_id)
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_header_projection_decode_failed"},
        ) from error


def decode_execution_producer_authority(
    value: Mapping[str, JsonValue],
) -> tuple[int, ExecutionStatus, str | None]:
    """Validate dispatch authority without borrowing Runtime policy content."""
    source, codec = _execution_projection_fields(value)
    payload = decode_envelope(value).value["payload"]
    policy = runtime_policy_reference(payload)
    if policy is not None:
        overrides = source.get("runtime_overrides", {})
        if (set(source).intersection(EXECUTION_POLICY_FIELDS) or not isinstance(overrides, Mapping)
                or set(overrides) - set(EXECUTION_POLICY_FIELDS)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "execution_producer_runtime_policy_overrides_invalid",
                },
            )
        for name in overrides:
            _execution_projection_field(overrides, name, codec)
    generation = _execution_projection_field(source, "producer_generation", codec)
    claim = _execution_projection_field(source, "producer_claim_id", codec)
    status = _execution_projection_field(source, "status", codec)
    seal = _execution_projection_field(source, "history_seal_digest", codec)
    if (generation < 0 or claim is not None and (not claim or generation < 1)
            or seal is not None and (len(seal) != 64 or any(char not in "0123456789abcdef" for char in seal))):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "persistence_codec",
                "reason": "execution_producer_generation_claim_or_seal_invalid",
            },
        )
    return generation, status, seal


def decode_execution_producer_control(
    value: Mapping[str, JsonValue],
) -> tuple[int, ExecutionStatus, bool, str | None]:
    """Validate history retention after its fixed Runtime policy is resolved."""
    source, codec = _execution_projection_fields(value)
    generation, status, seal = decode_execution_producer_authority(value)
    durable_trace = _execution_projection_field(source, "durable_trace", codec)
    if seal is not None and not durable_trace:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "non_durable_trace_has_producer_seal"},
        )
    return generation, status, durable_trace, seal


def decode_execution_event_control(value: Mapping[str, JsonValue]) -> tuple[str, int, int]:
    """Read the owner's event cursor and revision without restoring payloads."""
    source, codec = _execution_projection_fields(value)
    identity, sequence, revision = (
        _execution_projection_field(source, name, codec)
        for name in ("execution_id", "event_seq", "revision")
    )
    try:
        validate_resource_id(identity)
        if type(sequence) is not int or sequence < 0 or type(revision) is not int or revision < 0:
            raise ValueError("invalid execution event control")
        return identity, sequence, revision
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_event_control_projection_decode_failed"},
        ) from error


def decode_execution_control(value: Mapping[str, JsonValue]) -> ExecutionControlRecord:
    """Project the fields consumed by producer and history publication guards."""
    source, codec = _execution_projection_fields(value)
    generation, status, seal = decode_execution_producer_authority(value)
    names = ("execution_id", "producer_claim_id", "budget_scope_id", "retention_closed")
    values = {name: _execution_projection_field(source, name, codec) for name in names}
    try:
        validate_resource_id(values["execution_id"])
        budget_scope = values["budget_scope_id"]
        if budget_scope is not None and (not isinstance(budget_scope, str) or not budget_scope.strip()):
            raise ValueError("execution budget scope is invalid")
        if not isinstance(values["retention_closed"], bool):
            raise TypeError("execution retention_closed must be bool")
        return ExecutionControlRecord(**values, status=status, producer_generation=generation,
                                      history_seal_digest=seal)
    except (AIError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_control_projection_decode_failed"},
        ) from error


def _validate_execution_view(view: ExecutionView, summary: Mapping[str, JsonValue]) -> None:
    # Preserve the owner's invariants for fields consumed by this projection.
    if view.budget_scope_id is not None and (
        not isinstance(view.budget_scope_id, str) or not view.budget_scope_id.strip()
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_view_budget_scope_invalid"},
        )
    if view.revision < 0:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_view_revision_negative"},
        )
    if summary["kind"] == "agent":
        if view.task_attempt != 0 or view.task_deadline_at is not None or view.task_next_attempt_at is not None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "agent_execution_view_has_task_attempt_fields"},
            )
    else:
        if (view.session_id is not None or view.lineage_kind is not ExecutionLineageKind.RUN
                or view.parent_execution_id is not None or view.parent_invocation_id is not None
                or view.agent_run_seq != 0
                or view.task_attempt < 0 or view.task_attempt > summary["max_attempts"]):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "task_execution_view_lineage_invalid"},
            )
    if view.lineage_kind is ExecutionLineageKind.SUBAGENT:
        if not view.parent_execution_id or not view.parent_invocation_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "subagent_execution_view_parent_identity_missing",
                },
            )
    elif view.parent_execution_id is not None or view.parent_invocation_id is not None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "root_execution_view_has_parent_identity"},
        )


def decode_execution_view(value: Mapping[str, JsonValue], *, tenant_id: str) -> tuple[ResourceRef, ExecutionView]:
    """Decode state from the verified admitted binding, without input or output."""
    source, codec = _execution_projection_fields(value)
    names = ("execution_id", "status", "lineage_kind", "parent_execution_id", "root_execution_id",
             "parent_invocation_id", "session_id", "task_attempt", "task_deadline_at",
             "task_next_attempt_at", "event_seq", "revision", "started_at", "agent_run_seq", "durable_trace", "restart_checkpoints", "created_at", "budget_scope_id")
    values = {name: _execution_projection_field(source, name, codec) for name in names}
    summary = _execution_binding_summary(_execution_projection_field(source, "binding", codec))
    principal_id = _execution_projection_field(source, "principal_id", codec)
    if not isinstance(principal_id, str) or not principal_id:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_view_principal_identity_invalid"},
        )
    result = source.get("result")
    terminal_at = None
    if result is not None:
        if (not isinstance(result, Mapping) or result.get("$dataclass") != "result_record"
                or not isinstance(result.get("fields"), Mapping)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "execution_view_result_wrapper_invalid"},
            )
        if type(result.get("schema")) is not int or result["schema"] != codec.version:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        result_fields = result["fields"]
        if "created_at" not in result_fields:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "execution_view_result_timestamp_missing"},
            )
        terminal_at = _decode_domain(result_fields["created_at"], datetime, codec, persisted=True)
        if terminal_at.tzinfo is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "execution_view_result_timestamp_not_timezone_aware",
                },
            )
    try:
        view = ExecutionView(**values,
            agent_id=summary["id"] if summary["kind"] == "agent" else None,
            task_id=summary["id"] if summary["kind"] == "task" else None,
            binding_kind=summary["kind"],
            terminal_at=terminal_at)
        _validate_execution_view(view, summary)
        return ResourceRef(ResourceKind.EXECUTION, view.execution_id, tenant_id, principal_id), view
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_view_projection_decode_failed"},
        ) from error


def decode_execution_metadata(value: Mapping[str, JsonValue], *, tenant_id: str) -> ExecutionMetadataRecord:
    """Project diagnostic metadata from the verified admitted binding."""
    header, view = decode_execution_view(value, tenant_id=tenant_id)
    source, codec = _execution_projection_fields(value)
    summary = _execution_binding_summary(_execution_projection_field(source, "binding", codec))
    names = ("updated_at", "error_code", "safe_error_details")
    values = {name: _execution_projection_field(source, name, codec) for name in names}
    refs = (None if summary["kind"] == "task" else
            _decode_domain(summary["capability_refs"], tuple[CapabilityRef, ...], codec, persisted=True))
    if values["updated_at"].tzinfo is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_metadata_update_time_not_timezone_aware"},
        )
    return ExecutionMetadataRecord(view=view, principal_id=header.owner_principal_id,
                                   capability_refs=refs, binding_digest=summary["binding_digest"], **values)


_PAYLOAD_PATHS = (
    ("stored_user_input",),
    ("terminal_details",),
    ("result",),
    ("result", "fields", "output"),
    ("recovery", "fields", "pending_tools"),
    ("recovery", "fields", "terminal_handoff"),
    ("recovery", "fields", "terminal_handoff", "fields", "output"),
    ("recovery", "fields", "terminal_handoff", "fields", "terminal_details"),
)


def execution_payload_slots(value: object) -> tuple[tuple[tuple[str, ...], Mapping], ...]:
    """Select declared payload owners, without entering application JSON."""
    if not isinstance(value, Mapping) or value.get("$dataclass") != "execution_record":
        return ()
    fields = value.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_payload_owner_fields_not_object"},
        )
    result = []
    for path in _PAYLOAD_PATHS:
        item = fields
        for name in path:
            item = item.get(name) if isinstance(item, Mapping) else None
        if item is not None:
            expected = {"stored_user_input": "stored_user_input", "pending_tools": "pending_tool_continuation",
                        "terminal_handoff": "recovery_terminal_handoff", "result": "result_record"}.get(path[-1], "stored_payload")
            if not isinstance(item, Mapping) or item.get("$dataclass") != expected:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "execution_payload_slot_discriminator_mismatch",
                    },
                )
            if native_text_reference(item) is not None and path not in {("result", "fields", "output"), ("recovery", "fields", "terminal_handoff", "fields", "output")}:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "native_text_reference_in_unsupported_execution_slot",
                    },
                )
            if native_user_input_reference(item) is not None and path != ("stored_user_input",):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "native_user_input_reference_in_unsupported_execution_slot",
                    },
                )
            if pending_operation_reference(item) is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "pending_operation_reference_outside_pending_arguments",
                    },
                )
            result.append((path, item))
            if path == ("recovery", "fields", "pending_tools") and "content" in item["fields"]:
                arguments = item["fields"].get("arguments")
                if not isinstance(arguments, Mapping) or set(arguments) != {str(index) for index in range(len(arguments))}:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "persistence_codec", "reason": "pending_arguments_index_map_invalid"},
                    )
                for index in range(len(arguments)):
                    argument = arguments[str(index)]
                    if not isinstance(argument, Mapping) or argument.get("$dataclass") != "stored_payload":
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "persistence_codec", "reason": "pending_argument_wrapper_invalid"},
                        )
                    if native_text_reference(argument) is not None or native_user_input_reference(argument) is not None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "persistence_codec",
                                "reason": "pending_argument_contains_unsupported_native_reference",
                            },
                        )
                    result.append(((*path, "fields", "arguments", str(index)), argument))
    return tuple(result)


def native_user_input_reference(value: Mapping) -> NativeUserInputReference | None:
    """Recognize a projection only within the declared accepted-input slot."""
    fields = value.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_user_input_fields_not_object"},
        )
    content = fields.get("content")
    if not isinstance(content, Mapping) or "$native_user_input" not in content:
        return None
    _validate_dataclass_wrapper(value, StoredUserInput, _CURRENT_CODEC, persisted=True)
    if set(fields) != {"content"}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "persistence_codec",
                "reason": "native_user_input_reference_has_inline_payload_fields",
            },
        )
    try:
        return NativeUserInputReference.from_json(content)
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_user_input_reference_fields_invalid"},
        ) from error


def validate_native_user_input(reference: NativeUserInputReference, value: object) -> StoredUserInput:
    from ..model import native_graph_input_content

    if (not isinstance(reference, NativeUserInputReference) or not isinstance(value, StoredUserInput)
            or native_graph_input_content(value) is None):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_user_input_projection_or_content_invalid"},
        )
    return value


def restore_native_user_input(reference: NativeUserInputReference, raw: bytes) -> StoredUserInput:
    """Authenticate a canonical accepted-input capture from its original native prompt."""
    from ..model import capture_native_graph_input

    try:
        messages = decode_model_messages(raw)
        if (len(messages) != 1 or not isinstance(messages[0], ModelRequest)
                or reference.part_index >= len(messages[0].parts)):
            raise ValueError("native input source is not a request part")
        part = messages[0].parts[reference.part_index]
        if not isinstance(part, UserPromptPart):
            raise ValueError("native input source is not a user prompt")
        return validate_native_user_input(reference, capture_native_graph_input(part.content, messages[0].metadata))
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_user_input_restore_failed"},
        ) from error


def native_text_reference(value: Mapping) -> NativeTextReference | None:
    """Recognize a projection only inside its declared result payload slot."""
    fields = value.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_text_fields_not_object"},
        )
    content = fields.get("content")
    if not isinstance(content, Mapping) or "$native_text" not in content:
        return None
    _validate_dataclass_wrapper(value, StoredPayload, _CURRENT_CODEC, persisted=True)
    if set(fields) != {"content"}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_text_reference_has_inline_payload_fields"},
        )
    try:
        return NativeTextReference.from_json(content)
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_text_reference_fields_invalid"},
        ) from error


def validate_native_text_payload(reference: NativeTextReference, payload: object) -> StoredPayload:
    if (not isinstance(payload, StoredPayload) or payload.kind != "inline" or payload.encoding != "json"
            or not isinstance(reference, NativeTextReference)):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_text_source_not_inline_json"},
        )
    value = payload.decode()
    if ((reference.projection == "text" and not isinstance(value, str))
            or (reference.projection == "assistant-text-output" and
                (not isinstance(value, dict) or set(value) != {"text"} or not isinstance(value["text"], str)))
            or (reference.projection == "tool-call-output" and not isinstance(value, dict))):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "native_text_payload_projection_mismatch"},
        )
    return payload


def pending_operation_reference(value: Mapping) -> str | None:
    """Recognize an admitted operation only in a pending argument owner slot."""
    fields = value.get("fields")
    content = fields.get("content") if isinstance(fields, Mapping) else None
    if not isinstance(content, Mapping) or "$pending_operation" not in content:
        return None
    _validate_dataclass_wrapper(value, StoredPayload, _CURRENT_CODEC, persisted=True)
    identity = content["$pending_operation"]
    if (set(fields) != {"content"} or set(content) != {"$pending_operation", "source"} or content.get("source") != "checkpoint"
            or not isinstance(identity, str) or not identity):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "pending_operation_reference_fields_invalid"},
        )
    return identity


def payload_reference(value: Mapping) -> tuple[str, str, str] | None:
    fields = value.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "payload_reference_owner_fields_not_object"},
        )
    if "content" not in fields:
        return None
    target = {"stored_user_input": StoredUserInput, "stored_payload": StoredPayload,
              "pending_tool_continuation": PendingToolContinuation,
              "recovery_terminal_handoff": RecoveryTerminalHandoff, "result_record": ResultRecord}.get(value.get("$dataclass"))
    if target is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "payload_reference_owner_discriminator_unknown"},
        )
    _validate_dataclass_wrapper(value, target, _CURRENT_CODEC, persisted=True)
    if (native_user_input_reference(value) is not None or native_text_reference(value) is not None
            or pending_operation_reference(value) is not None):
        return None
    reference = execution_payload_reference(fields["content"])
    expected = ({"content", "output", "terminal_details"} if target is RecoveryTerminalHandoff else
                {"content", "output"} if target is ResultRecord else
                {"content", "arguments"} if target is PendingToolContinuation else {"content"})
    if reference is None or set(fields) != expected:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "payload_reference_missing_or_conflicting_fields"},
        )
    return reference


def map_execution_payload_slots(value: Mapping, mapper: Callable[[Mapping], JsonValue]) -> dict:
    fields = dict(value["fields"])
    # Child reference slots must be rewritten before replacing their whole
    # typed parent; a restored handoff no longer has the wrapper-only output slot.
    for path, payload in reversed(execution_payload_slots(value)):
        current = fields
        for name in path[:-1]:
            current[name] = dict(current[name])
            current = current[name]
        current[path[-1]] = mapper(current[path[-1]])
    return {**value, "fields": fields}


EXECUTION_POLICY_FIELDS = (
    "mode", "planning", "thinking", "tool_effects", "session_context",
    "restart_checkpoints", "durable_trace", "conversation",
)


def runtime_policy_reference(value: object) -> tuple[str, str, str] | None:
    """Read the fixed policy owner only from its declared execution slot."""
    if not isinstance(value, Mapping) or value.get("$dataclass") != "execution_record":
        return None
    fields = value.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "runtime_policy_owner_fields_not_object"},
        )
    reference = fields.get("runtime_policy")
    if reference is None:
        if "runtime_overrides" in fields:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "runtime_policy_overrides_without_reference"},
            )
        return None
    if not isinstance(reference, Mapping) or "$runtime_policy" not in reference:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "runtime_policy_reference_marker_missing"},
        )
    return _execution_content_reference(reference, "$runtime_policy")


def encode_execution_content(
    value: ExecutionRecord, payloads: Mapping[int, JsonValue],
    *, binding: JsonValue | None = None, policy: JsonValue | None = None,
    policy_overrides: Mapping[str, JsonValue] | None = None,
    terminal_details: JsonValue | None = None,
) -> JsonValue:
    """Encode references only in the declared input and result owner slots."""
    def input_encoder(item: object, codec: _VersionCodec, persisted: bool) -> Mapping[str, JsonValue]:
        if id(item) in payloads:
            return payloads[id(item)]["fields"]
        return _encode_v1_stored_user_input(item, codec, persisted)
    def output_encoder(item: object, codec: _VersionCodec, persisted: bool) -> Mapping[str, JsonValue]:
        return {name: (payloads[id(getattr(item, name))]
            if name == "output" and id(getattr(item, name)) in payloads else
            _encode_domain(getattr(item, name), codec, persisted=persisted))
            for name in _dataclass_fields(type(item))}
    def recovery_content_encoder(item: object, codec: _VersionCodec, persisted: bool) -> Mapping[str, JsonValue]:
        if id(item) in payloads:
            return payloads[id(item)]["fields"]
        return {name: _encode_domain(getattr(item, name), codec, persisted=persisted)
                for name in _dataclass_fields(type(item))}
    def execution_encoder(item: object, codec: _VersionCodec, persisted: bool) -> Mapping[str, JsonValue]:
        encoded = dict(_encode_v1_execution_record(item, codec, persisted, binding=binding))
        if policy is not None:
            for name in EXECUTION_POLICY_FIELDS:
                encoded.pop(name)
            encoded["runtime_policy"] = policy
            if policy_overrides:
                encoded["runtime_overrides"] = dict(policy_overrides)
        if terminal_details is not None or not item.safe_error_details and item.error_diagnostics is None:
            encoded.pop("safe_error_details", None)
            encoded.pop("error_diagnostics", None)
            encoded["terminal_details"] = terminal_details
        return encoded
    codec = replace(_CURRENT_CODEC, dataclass_encoders={**_CURRENT_CODEC.dataclass_encoders,
        "execution_record": execution_encoder,
        "stored_user_input": input_encoder, "result_record": recovery_content_encoder,
        "recovery_terminal_outcome": output_encoder,
        "pending_tool_continuation": recovery_content_encoder,
        "recovery_terminal_handoff": recovery_content_encoder,
    })
    return _encode_domain(value, codec, persisted=True)


def execution_payload_reference(value: object) -> tuple[str, str, str] | None:
    """Recognize a storage reference only in a typed StoredPayload slot."""
    if not isinstance(value, Mapping) or "$execution_payload" not in value:
        return None
    return _execution_content_reference(value, "$execution_payload")


def _restore_pending_arguments(template: Mapping, arguments: Mapping, operations: Mapping = {}) -> dict:
    if not isinstance(arguments, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "pending_arguments_reference_map_not_object"},
        )
    fields_value = dict(template["fields"])
    index = 0
    for name in ("approvals", "calls"):
        sequence = fields_value.get(name)
        if not isinstance(sequence, Mapping) or set(sequence) != {"$tuple"} or not isinstance(sequence["$tuple"], list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "pending_call_sequence_wrapper_invalid"},
            )
        restored = []
        for call in sequence["$tuple"]:
            if not isinstance(call, Mapping) or call.get("$dataclass") != "pending_deferred_call" or str(index) not in arguments:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "pending_call_wrapper_or_argument_slot_missing",
                    },
                )
            argument = arguments[str(index)]
            identity = pending_operation_reference(argument)
            if identity is None:
                restored.append({**call, "fields": {**call["fields"], "arguments_payload": argument}})
            else:
                source = operations.get(("pending-operation", identity))
                fields = call.get("fields")
                if (not isinstance(source, (ToolOperationRecord, PendingOperationSource)) or source.arguments_payload is None
                        or not isinstance(fields, Mapping) or set(fields) != {"operation_id", "metadata"}
                        or fields["operation_id"] != identity or source.tool_operation_id != identity):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "persistence_codec",
                            "reason": "pending_argument_receipt_source_or_identity_invalid",
                        },
                    )
                restored.append({**call, "fields": {
                    "operation_id": identity, "metadata": fields["metadata"],
                    "tool_call_id": source.tool_call_id, "tool_name": source.tool_name,
                    "capability_ref": _encode_persisted_domain(source.capability_ref),
                    "arguments_payload": _encode_persisted_domain(source.arguments_payload),
                }})
            index += 1
        fields_value[name] = {"$tuple": restored}
    if set(arguments) != {str(position) for position in range(index)}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "pending_argument_reference_indexes_inconsistent"},
        )
    return {**template, "fields": fields_value}


def _execution_payload_codec(codec: _VersionCodec, payloads: Mapping) -> _VersionCodec:
    def decoder(original: DataclassDecoder) -> DataclassDecoder:
        def decode_payload(raw: Mapping[str, object], current: _VersionCodec, persisted: bool) -> object:
            content = raw.get("content")
            if isinstance(content, Mapping) and "$native_user_input" in content:
                if original is not _decode_v1_stored_user_input:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "persistence_codec",
                            "reason": "native_user_input_in_incompatible_payload_slot",
                        },
                    )
                try:
                    reference = NativeUserInputReference.from_json(content)
                except (TypeError, ValueError, KeyError) as error:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "persistence_codec",
                            "reason": "referenced_native_user_input_decode_failed",
                        },
                    ) from error
            elif isinstance(content, Mapping) and "$native_text" in content:
                if original is not _decode_v1_stored_payload:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "persistence_codec",
                            "reason": "native_text_in_incompatible_payload_slot",
                        },
                    )
                try:
                    reference = NativeTextReference.from_json(content)
                except (TypeError, ValueError, KeyError) as error:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "persistence_codec", "reason": "referenced_native_text_decode_failed"},
                    ) from error
            else:
                reference = execution_payload_reference(content)
            if reference is None:
                return original(raw, current, persisted)
            if set(raw) not in ({"content"}, {"content", "output"}, {"content", "arguments"}, {"content", "output", "terminal_details"}) or reference not in payloads:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "payload_reference_shape_or_source_invalid"},
                )
            selected = payloads[reference]
            if isinstance(selected, Mapping) and selected.get("$dataclass") == "pending_tool_continuation":
                if set(raw) != {"content", "arguments"}:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "persistence_codec",
                            "reason": "pending_tool_continuation_requires_arguments",
                        },
                    )
                restored = _restore_pending_arguments(selected, raw["arguments"], payloads)
                return _decode_domain(restored, PendingToolContinuation, current, persisted=True)
            if isinstance(selected, Mapping) and selected.get("$dataclass") in {"result_record", "recovery_terminal_handoff"}:
                expected = {"content", "output", "terminal_details"} if selected["$dataclass"] == "recovery_terminal_handoff" else {"content", "output"}
                if set(raw) != expected:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={
                            "phase": "persistence_codec",
                            "reason": "execution_terminal_reference_fields_invalid",
                        },
                    )
                output = _decode_domain(raw["output"], StoredPayload | None, current, persisted=True)
                restored = dict(selected)
                fields_value = dict(restored["fields"])
                if selected["$dataclass"] == "result_record":
                    fields_value["output"] = _encode_domain(output, current, persisted=True)
                    target = ResultRecord
                else:
                    outcome = dict(fields_value["outcome"])
                    details_payload = _decode_domain(raw["terminal_details"], StoredPayload | None, current, persisted=True)
                    details = decode_execution_terminal_details(details_payload)
                    outcome["fields"] = {**outcome["fields"], **details, "output": _encode_domain(output, current, persisted=True)}
                    fields_value["outcome"] = outcome
                    target = RecoveryTerminalHandoff
                restored["fields"] = fields_value
                return _decode_domain(restored, target, current, persisted=True)
            if isinstance(reference, NativeUserInputReference):
                return validate_native_user_input(reference, selected)
            return validate_native_text_payload(reference, selected) if isinstance(reference, NativeTextReference) else selected
        return decode_payload
    current = replace(codec, dataclass_decoders={**codec.dataclass_decoders,
        "result_record": decoder(lambda raw, current, persisted:
            _decode_dataclass_fields(raw, ResultRecord, current, persisted=persisted)),
        "stored_payload": decoder(_decode_v1_stored_payload),
        "stored_user_input": decoder(_decode_v1_stored_user_input),
        "pending_tool_continuation": decoder(lambda raw, current, persisted:
            _decode_dataclass_fields(raw, PendingToolContinuation, current, persisted=persisted)),
        "recovery_terminal_handoff": decoder(lambda raw, current, persisted:
            _decode_dataclass_fields(raw, RecoveryTerminalHandoff, current, persisted=persisted)),
    })
    return current


def decode_execution_payload(value: Mapping, payloads: Mapping) -> object:
    targets = {"stored_user_input": StoredUserInput, "stored_payload": StoredPayload,
               "pending_tool_continuation": PendingToolContinuation,
               "recovery_terminal_handoff": RecoveryTerminalHandoff, "result_record": ResultRecord}
    target = targets.get(value.get("$dataclass"))
    if target is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_payload_slot_unknown"},
        )
    return _decode_domain(value, target, _execution_payload_codec(_CURRENT_CODEC, payloads), persisted=True)


def decode_execution_content(
    value: Mapping[str, JsonValue], payloads: Mapping[tuple[str, str, str] | NativeTextReference | NativeUserInputReference, StoredPayload | StoredUserInput],
    *, timeline: bool = False, result: bool = False,
) -> ExecutionRecord | ExecutionTimelineRecord | ExecutionResultRecord:
    """Inject verified immutable bodies without encoding or decoding them again."""
    envelope = decode_envelope(value)
    codec = _VERSION_CODECS.get(envelope.version)
    if codec is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    current = _execution_payload_codec(codec, payloads)
    if result:
        return decode_execution_result(value, codec=current)
    if timeline:
        return decode_execution_timeline(value, codec=current)
    if envelope.value.get("type") != "execution_record":
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_content_envelope_type_mismatch"},
        )
    return _decode_domain(envelope.value.get("payload"), ExecutionRecord, current, persisted=True)


def decode_execution_timeline(value: Mapping[str, JsonValue], *, codec: _VersionCodec | None = None) -> ExecutionTimelineRecord:
    """Validate the envelope and strictly decode only the read-only timeline fields."""
    envelope = decode_envelope(value)
    try:
        if envelope.version not in _VERSION_CODECS or envelope.value.get("type") != "execution_record":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "execution_timeline_envelope_type_or_version_invalid",
                },
            )
        payload = envelope.value["payload"]
        if not isinstance(payload, Mapping) or payload.get("$dataclass") != "execution_record":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "execution_timeline_payload_discriminator_mismatch",
                },
            )
        _require_required_keys(payload, frozenset({"$dataclass", "schema", "fields"}))
        if type(payload["schema"]) is not int or payload["schema"] != envelope.version:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        source = payload["fields"]
        if not isinstance(source, Mapping) or "runtime_policy" in source or "runtime_overrides" in source:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "execution_timeline_fields_or_policy_invalid"},
            )
        codec = codec or _VERSION_CODECS[envelope.version]
        source = _execution_terminal_fields(source, codec, persisted=True)
        values = {}
        for name, (target, _init) in _dataclass_fields(ExecutionTimelineRecord).items():
            if name in source:
                values[name] = _decode_domain(source[name], target, codec, persisted=True)
                continue
            # The projection inherits omission semantics from its canonical owner,
            # not a separately maintained set of timeline defaults.
            declaration = next(field for field in fields(ExecutionRecord) if field.name == name)
            if declaration.default is not MISSING:
                values[name] = declaration.default
            elif declaration.default_factory is not MISSING:
                values[name] = declaration.default_factory()
            else:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "execution_timeline_start_timestamp_missing",
                    },
                )
        return ExecutionTimelineRecord(**values)
    except (KeyError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_timeline_projection_decode_failed"},
        ) from error


def encode_session_turn_commit(value: SessionTurnCommit) -> Mapping[str, JsonValue]:
    """Encode the current flat conversation commit row."""
    encoded = cast(Mapping[str, JsonValue], encode_domain(value))
    return {"version": 1, **cast(Mapping[str, JsonValue], encoded["fields"])}


def decode_session_turn_commit(value: object) -> SessionTurnCommit:
    """Decode terminal turn metadata with the same contract as domain values."""
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "session_turn_commit_not_object"},
        )
    version = value.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "session_turn_commit_version_invalid"},
        )
    return decode_domain({
        "$dataclass": "session_turn_commit",
        "fields": {key: item for key, item in value.items() if key != "version"},
    }, SessionTurnCommit)


def _decode_enveloped_domain(
    value: Mapping[str, JsonValue],
    target: type[DomainT],
    *,
    payload_transform: Callable[[JsonValue], JsonValue] | None = None,
) -> DomainT:
    """Decode persisted domain data without losing its envelope version."""
    envelope = decode_envelope(value)
    _require_required_keys(envelope.value, frozenset({"type", "payload"}))
    codec = _VERSION_CODECS.get(envelope.version)
    if codec is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    expected_type = _codec_wire_type_id(target, codec)
    actual_type = envelope.value.get("type")
    payload = envelope.value.get("payload")
    if not isinstance(actual_type, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "domain_envelope_type_not_text"},
        )
    if actual_type not in codec.domain_types and actual_type not in codec.enum_types:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    if actual_type != expected_type or payload is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "domain_envelope_type_mismatch_or_payload_missing"},
        )
    if payload_transform is not None:
        payload = payload_transform(payload)
    return _decode_domain(payload, target, codec, persisted=True)


def _execution_binding_summary(binding: AgentBindingContract | TaskBindingContract) -> dict[str, JsonValue]:
    """Derive read-only view fields from the complete admitted contract."""
    if isinstance(binding, AgentBindingContract):
        return {"kind": "agent", "id": binding.agent_spec.id,
                "revision": binding.agent_spec.revision, "max_attempts": None,
                "capability_refs": _encode_persisted_domain(binding.capability_refs), "binding_digest": binding.binding_digest}
    return {"kind": "task", "id": binding.id, "revision": binding.revision,
            "max_attempts": binding.max_attempts, "capability_refs": None, "binding_digest": binding.binding_digest}


def _execution_content_reference(value: Mapping, marker: str) -> tuple[str, str, str]:
    expected = {marker, "archive_scope", "content_scope"}
    if set(value) != expected:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "execution_content_reference_fields_invalid"},
        )
    identity, scope, content_scope = value[marker], value["archive_scope"], value["content_scope"]
    validate_archive_group_id(scope)
    decode_archive_scope(content_scope)
    validate_archive_content_identity(identity)
    return scope, content_scope, identity


TOOL_PAYLOAD_CODEC = "execution-payload"
_TOOL_PAYLOAD_SLOTS = ("arguments_payload", "result_payload", "error_payload")


def tool_payload_slots(value: object) -> Iterator[tuple[str, Mapping]]:
    if not isinstance(value, Mapping) or value.get("$dataclass") != "tool_operation":
        return
    fields = value.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "tool_payload_owner_fields_not_object"},
        )
    for name in _TOOL_PAYLOAD_SLOTS:
        payload = fields.get(name)
        if payload is not None:
            if not isinstance(payload, Mapping) or payload.get("$dataclass") != "stored_payload":
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "tool_payload_slot_discriminator_mismatch"},
                )
            if native_tool_result_reference(payload) is not None and name != "result_payload":
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "native_tool_result_in_unsupported_slot"},
                )
            if native_tool_arguments_reference(payload) is not None and name != "arguments_payload":
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "native_tool_arguments_in_unsupported_slot"},
                )
            if native_tool_error_reference(payload) is not None and name != "error_payload":
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "native_tool_error_in_unsupported_slot"},
                )
            yield name, payload


def _native_tool_payload_reference(
    payload: Mapping,
    *,
    kind: str,
    decode: Callable[[Mapping[str, JsonValue]], DomainT],
) -> DomainT | None:
    fields = payload.get("fields")
    if not isinstance(fields, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": f"{kind}_fields_not_object"},
        )
    content = fields.get("content")
    if not isinstance(content, Mapping) or f"${kind}" not in content:
        return None
    _validate_dataclass_wrapper(payload, StoredPayload, _CURRENT_CODEC, persisted=True)
    if set(fields) != {"content"}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={
                "phase": "persistence_codec",
                "reason": f"{kind}_reference_has_inline_payload_fields",
            },
        )
    try:
        return decode(content)
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": f"{kind}_reference_fields_invalid"},
        ) from error


def native_tool_result_reference(payload: Mapping) -> NativeToolResultReference | None:
    """Recognize only the declared immutable tool receipt projection wrapper."""
    return _native_tool_payload_reference(
        payload, kind="native_tool_result", decode=NativeToolResultReference.from_json,
    )


def native_tool_arguments_reference(payload: Mapping) -> NativeToolArgumentsReference | None:
    """Recognize only the declared immutable tool argument projection wrapper."""
    return _native_tool_payload_reference(
        payload, kind="native_tool_arguments", decode=NativeToolArgumentsReference.from_json,
    )


def native_tool_error_reference(payload: Mapping) -> NativeToolErrorReference | None:
    """Recognize the fixed event source only in a declared tool failure slot."""
    return _native_tool_payload_reference(
        payload, kind="native_tool_error", decode=NativeToolErrorReference.from_json,
    )


def tool_payload_reference(payload: Mapping) -> tuple[str, str, str] | None:
    """Tool facts use the same canonical Step payload owner as continuations."""
    if native_tool_result_reference(payload) is not None or native_tool_arguments_reference(payload) is not None or native_tool_error_reference(payload) is not None:
        return None
    return payload_reference(payload)


def map_tool_payload_slots(value: Mapping, mapper: Callable[[Mapping], JsonValue]) -> dict:
    slots = tuple(tool_payload_slots(value))
    if not slots:
        return dict(value)
    fields = dict(value["fields"])
    for name, payload in slots:
        fields[name] = mapper(payload)
    return {**value, "fields": fields}


def encode_agent_binding_content(binding: AgentBindingContract) -> bytes:
    """Use the canonical complete contract shared by execution and capture owners."""
    if not isinstance(binding, AgentBindingContract):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "agent_binding_contract_type_mismatch"},
        )
    return canonical_json_bytes(_encode_persisted_domain(binding))


def decode_agent_binding_content(raw: bytes) -> AgentBindingContract:
    """Validate the persisted contract wrapper before restoring a capture slot."""
    try:
        return _decode_domain(json.loads(raw), AgentBindingContract, _CURRENT_CODEC, persisted=True)
    except (TypeError, ValueError, KeyError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "agent_binding_contract_decode_failed"},
        ) from error


def agent_binding_content_summary(binding: AgentBindingContract) -> dict[str, JsonValue]:
    """Derive the existing execution binding view, never a second identity."""
    return _execution_binding_summary(binding)


def binding_reference(value: object) -> tuple[str, str, str] | None:
    """Recognize only the fixed complete-binding owner, without a derived copy."""
    if not isinstance(value, Mapping) or "$execution_binding" not in value:
        return None
    return _execution_content_reference(value, "$execution_binding")


def iter_runtime_object_refs(
    value: JsonValue,
    *,
    default_domain: PersistenceDomain,
) -> Iterator[tuple[PersistenceDomain, ObjectRef]]:
    """Yield object references without depending on a storage backend."""
    yield from _iter_runtime_object_refs(value, default_domain, _CURRENT_CODEC)


def iter_runtime_object_dependencies(
    reference: ObjectRef,
    payload: bytes,
    *,
    default_domain: PersistenceDomain,
) -> Iterator[tuple[PersistenceDomain, ObjectRef]]:
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "object_dependency_manifest_decode_failed"},
        ) from error
    if not isinstance(manifest, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "object_dependency_manifest_not_object"},
        )

    if reference.key.startswith("v1/asset-snapshot/"):
        if (
            manifest.get("kind") != "asset-snapshot"
            or manifest.get("format_version") != 1
            or not isinstance(manifest.get("entries"), list)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={
                    "phase": "persistence_codec",
                    "reason": "asset_snapshot_manifest_kind_version_or_entries_invalid",
                },
            )
        for item in cast(list[object], manifest["entries"]):
            if not isinstance(item, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "asset_snapshot_entry_not_object"},
                )
            content = item.get("content")
            if not isinstance(content, Mapping) or not {
                "key",
                "digest",
                "size",
            }.issubset(content):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "asset_snapshot_content_reference_fields_missing",
                    },
                )
            size = content["size"]
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "asset_snapshot_content_size_invalid"},
                )
            try:
                nested = ObjectRef(
                    reference.store_id,
                    cast(str, content["key"]),
                    cast(str, content["digest"]),
                    size,
                )
            except (TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "asset_snapshot_object_reference_invalid"},
                ) from error
            yield default_domain, nested
        return


def _iter_runtime_object_refs(
    value: object,
    domain: PersistenceDomain,
    codec: _VersionCodec,
) -> Iterator[tuple[PersistenceDomain, ObjectRef]]:
    if isinstance(value, StoredPayload):
        for reference in value.object_refs():
            yield domain, reference
        return
    if isinstance(value, ObjectRef):
        yield domain, value
        return
    if isinstance(value, RuntimePayloadRef):
        source_domain = value.source_domain or domain
        yield from _iter_runtime_object_refs(value.payload, source_domain, codec)
        return
    if isinstance(value, AgentBindingContract):
        return
    if isinstance(value, Mapping):
        dataclass_name = value.get("$dataclass")
        if dataclass_name == codec.wire_ids.get(TaskNode):
            fields = value.get("fields")
            if not isinstance(fields, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "task_node_object_owner_fields_not_object"},
                )
            task_input = _decode_domain(fields.get("input"), object, codec, persisted="schema" in value)
            prompt = task_input.get("prompt") if isinstance(task_input, Mapping) else None
            if (fields.get("input_semantics") == "agent-task-input-v1"
                    and isinstance(prompt, Mapping) and prompt.get("kind") == "stored-user-content-v1"):
                stored = cast(StoredUserInput, _decode_domain(prompt.get("value"), StoredUserInput, codec))
                yield from _iter_runtime_object_refs(stored.payload, PersistenceDomain.TASK, codec)
        if dataclass_name == codec.wire_ids.get(ToolOperationRecord):
            for _name, payload in tool_payload_slots(value):
                reference = native_tool_result_reference(payload)
                if reference is not None:
                    for attachment in reference.object_refs():
                        yield domain, attachment
            fields_value = map_tool_payload_slots(value,
                lambda payload: None if tool_payload_reference(payload) is not None or native_tool_result_reference(payload) is not None or native_tool_arguments_reference(payload) is not None or native_tool_error_reference(payload) is not None else payload)["fields"]
            for item in fields_value.values():
                yield from _iter_runtime_object_refs(item, domain, codec)
            return
        if dataclass_name == codec.wire_ids.get(ExecutionRecord):
            fields_value = value.get("fields")
            if not isinstance(fields_value, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_codec", "reason": "execution_object_owner_fields_not_object"},
                )
            def skip_content(payload: Mapping) -> JsonValue:
                return None if payload_reference(payload) is not None or native_text_reference(payload) is not None or native_user_input_reference(payload) is not None or pending_operation_reference(payload) is not None else payload
            fields_value = map_execution_payload_slots(value, skip_content)["fields"]
            for key, item in fields_value.items():
                if (
                    key == "binding"
                    and isinstance(item, Mapping)
                    and "$dataclass" not in item
                ):
                    if binding_reference(item) is not None:
                        # The shared binding owns no object references. Its
                        # content row is retained by the archive closure walker.
                        continue
                    binding = _decode_external(
                        item,
                        AgentBindingContract,
                        codec,
                        persisted=True,
                    )
                    if not isinstance(binding, AgentBindingContract):
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={
                                "phase": "persistence_codec",
                                "reason": "execution_object_owner_agent_binding_invalid",
                            },
                        )
                    continue
                yield from _iter_runtime_object_refs(item, domain, codec)
            return
        if dataclass_name == codec.wire_ids.get(PendingDeferredCall):
            fields_value = value.get("fields")
            if not isinstance(fields_value, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "persistence_codec",
                        "reason": "pending_call_object_owner_fields_not_object",
                    },
                )
            for key, item in fields_value.items():
                yield from _iter_runtime_object_refs(
                    item, PersistenceDomain.CHECKPOINT if key == "arguments_payload" else domain, codec,
                )
            return
        if dataclass_name == codec.wire_ids[RuntimePayloadRef]:
            decoded = _decode_domain(
                value,
                RuntimePayloadRef,
                codec,
                persisted="schema" in value,
            )
            yield from _iter_runtime_object_refs(decoded, domain, codec)
            return
        if dataclass_name == codec.wire_ids[StoredUserInput]:
            decoded = _decode_domain(value, StoredUserInput, codec, persisted="schema" in value)
            yield from _iter_runtime_object_refs(decoded.payload, domain, codec)
            return
        if dataclass_name == codec.wire_ids[StoredPayload]:
            decoded = _decode_domain(value, StoredPayload, codec, persisted="schema" in value)
            yield from _iter_runtime_object_refs(decoded, domain, codec)
            return
        if dataclass_name == codec.wire_ids[ObjectRef]:
            decoded = _decode_domain(value, ObjectRef, codec, persisted="schema" in value)
            yield domain, decoded
            return
        if dataclass_name == codec.wire_ids.get(RecoveryTerminalOutcome):
            fields_value = value.get("fields")
            if isinstance(fields_value, Mapping):
                output = fields_value.get("output")
                source_domain = _decode_runtime_domain(
                    fields_value.get("object_source_domain"),
                    domain,
                    codec,
                )
                if output is not None:
                    yield from _iter_runtime_object_refs(
                        output,
                        source_domain,
                        codec,
                    )
                for key, item in fields_value.items():
                    if key not in {"output", "object_source_domain"}:
                        yield from _iter_runtime_object_refs(item, domain, codec)
                return
        if {"kind", "digest", "size"}.issubset(value):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_codec", "reason": "invalid_untyped_runtime_object_reference"},
            )
        for item in value.values():
            yield from _iter_runtime_object_refs(item, domain, codec)
        return
    if isinstance(value, (list, tuple, frozenset)):
        for item in value:
            yield from _iter_runtime_object_refs(item, domain, codec)


def _decode_runtime_domain(
    value: object,
    default: PersistenceDomain,
    codec: _VersionCodec,
) -> PersistenceDomain:
    if value is None:
        return default
    try:
        result = _decode_domain(value, PersistenceDomain, codec)
    except AIError:
        raise
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "runtime_domain_decode_failed"},
        ) from error
    if not isinstance(result, PersistenceDomain):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "decoded_value_is_not_runtime_domain"},
        )
    return result


def _operation_key_wire(value: str) -> bytes:
    if not 2 <= len(value) <= 2 * OPERATION_KEY_MAX_BYTES:
        raise ValueError("operation key encoding length is invalid")
    result = bytes.fromhex(value)
    if result.hex() != value:
        raise ValueError("operation key must be canonical lowercase hex")
    return result


def _stream_key_wire(value: str) -> bytes:
    if not 2 <= len(value) <= 2 * STREAM_KEY_MAX_BYTES:
        raise ValueError("stream key encoding length is invalid")
    result = bytes.fromhex(value)
    if result.hex() != value:
        raise ValueError("stream key encoding is not canonical")
    return validate_stream_key(result)


def _record_key_wire(value: str) -> bytes:
    if not 2 <= len(value) <= 2 * RECORD_KEY_MAX_BYTES:
        raise ValueError("record key encoding length is invalid")
    result = bytes.fromhex(value)
    if result.hex() != value:
        raise ValueError("record key encoding is not canonical")
    return validate_record_key(result)


def _optional_parent_key(value: object) -> bytes | None:
    if value is None:
        return None
    if not isinstance(value, str) or not 2 <= len(value) <= 2 * PARENT_KEY_MAX_BYTES:
        raise ValueError("parent key encoding length is invalid")
    result = bytes.fromhex(value)
    if result.hex() != value:
        raise ValueError("parent key encoding is not canonical")
    return validate_parent_key(result)


def _optional_relation_key(value: object) -> bytes | None:
    if value is None:
        return None
    if not isinstance(value, str) or not 2 <= len(value) <= 2 * RELATION_KEY_MAX_BYTES:
        raise ValueError("relation key must be bounded canonical lowercase hex or null")
    result = bytes.fromhex(value)
    if result.hex() != value:
        raise ValueError("relation key must be canonical lowercase hex")
    return validate_relation_key(result)


def _encode_step_envelope(value: object) -> dict[str, JsonValue]:
    return encode_envelope(
        {
            "type": wire_type_id(value),
            "payload": _encode_persisted_domain(value),
        }
    )


def _decode_step_envelope(value: Mapping[str, JsonValue]) -> object:
    envelope = decode_envelope(value)
    _require_required_keys(envelope.value, frozenset({"type", "payload"}))
    codec = _VERSION_CODECS.get(envelope.version)
    if codec is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    kind = envelope.value.get("type")
    if not isinstance(kind, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "step_envelope_type_not_text"},
        )
    targets = {
        "agent_run_record": AgentRunRecord,
        "step_event": StepEvent,
        "stored_agent_run_checkpoint": StoredAgentRunCheckpoint,
        "model_interaction": ModelInteractionRecord,
    }
    target = targets.get(kind)
    if target is None:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    expected = _codec_wire_type_id(target, codec)
    if kind != expected:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "step_envelope_type_mismatch"},
        )
    payload = envelope.value["payload"]
    if payload is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_codec", "reason": "step_envelope_payload_missing"},
        )
    return _decode_domain(payload, target, codec, persisted=True)


__all__ = ["decode_execution_attachment_input", "execution_prepared_handoff_candidate", "execution_prepared_handoff", "decode_execution_observation", "decode_execution_event_control", "decode_tool_operation_metadata", "decode_execution_membership", "pending_operation_reference", "native_tool_error_reference", "native_tool_arguments_reference", "decode_execution_producer_authority", "decode_execution_terminal_details", "decode_execution_payload", "EXECUTION_POLICY_FIELDS", "runtime_policy_reference", "encode_agent_binding_content", "decode_agent_binding_content", "agent_binding_content_summary", "native_user_input_reference", "validate_native_user_input", "restore_native_user_input", "native_tool_result_reference", "validate_native_text_payload", "native_text_reference", "TOOL_PAYLOAD_CODEC", "tool_payload_slots", "tool_payload_reference", "map_tool_payload_slots", "decode_execution_metadata", 'decode_execution_control', 'decode_execution_result', 'decode_execution_retention', 'CURRENT_DATA_VERSION', 'CanonicalEnvelope', '_decode_enveloped_domain', '_decode_step_envelope', 'binding_reference', 'execution_payload_reference', 'execution_payload_slots', 'payload_reference', 'map_execution_payload_slots', 'encode_execution_content', 'decode_execution_content', 'decode_domain', 'decode_envelope', 'decode_fact', 'decode_operation', 'decode_record', 'decode_session_turn_commit', 'decode_execution_timeline', 'decode_execution_header', 'decode_execution_view', 'decode_execution_producer_control', 'encode_domain', 'encode_envelope', 'encode_fact', 'encode_operation', 'encode_record', 'encode_session_turn_commit', 'iter_runtime_object_dependencies', 'iter_runtime_object_refs', 'parse_envelope', 'wire_type_id']

