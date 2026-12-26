#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime persistence wire contracts."""

import copy
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from linktools.ai.core import SessionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence._domain_codec import _encode_persisted_domain
from linktools.ai.persistence.codec import _decode_enveloped_domain, _decode_step_envelope, wire_type_id
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence.contracts import (
    ContextProjection,
    ModelInteractionRecord,
    RuntimePayloadRef,
    SessionRecord,
)
from linktools.ai.storage import StoredPayload
from linktools.ai.persistence._step_contracts import AgentRunRecord
from linktools.ai.task import TaskNode


def _session() -> SessionRecord:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return SessionRecord(
        session_id="session",
        owner_principal_id="owner",
        agent_id="agent",
        status=SessionStatus.OPEN,
        revision=0,
        cwd=None,
        metadata={},
        created_at=now,
        updated_at=now,
        closed_at=None,
        active_execution_id=None,
        history_id="history",
    )


def _envelope(payload: object, *, wire_id: str = "session_record") -> dict[str, object]:
    return {"v": 1, "value": {"type": wire_id, "payload": payload}}


def test_persisted_session_round_trips() -> None:
    session = _session()
    payload = _encode_persisted_domain(session)

    assert payload["schema"] == 1
    assert _decode_enveloped_domain(_envelope(payload), SessionRecord) == session


def test_persisted_session_allows_additive_unknown_fields() -> None:
    session = _session()
    additive = copy.deepcopy(_encode_persisted_domain(session))
    additive["future_payload_field"] = {"future": True}
    additive["fields"]["future_metadata"] = {"future": True}
    additive["fields"]["status"]["future_enum_field"] = {"future": True}
    envelope = _envelope(additive)
    envelope["future_envelope_field"] = {"future": True}
    envelope["value"]["future_value_field"] = {"future": True}
    assert _decode_enveloped_domain(envelope, SessionRecord) == session


def test_persisted_session_uses_declared_history_id_default() -> None:
    session = _session()
    payload = copy.deepcopy(_encode_persisted_domain(session))
    payload["fields"].pop("history_id")
    assert _decode_enveloped_domain(_envelope(payload), SessionRecord) == replace(session, history_id=None)

def test_persisted_session_v1_field_set_is_stable() -> None:
    payload = _encode_persisted_domain(_session())
    assert set(payload["fields"]) == {
        "session_id",
        "owner_principal_id",
        "status",
        "revision",
        "cwd",
        "metadata",
        "created_at",
        "updated_at",
        "closed_at",
        "active_execution_id",
        "agent_id",
        "continuation",
        "history_quality",
        "history_id",
        "timeline_parent_session_id",
        "timeline_parent_turn_seq",
        "repository_instruction_scopes",
    }


def test_persisted_session_rejects_missing_required_field() -> None:
    payload = copy.deepcopy(_encode_persisted_domain(_session()))
    payload["fields"].pop("status")

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(_envelope(payload), SessionRecord)

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_persisted_session_rejects_malformed_known_field() -> None:
    payload = copy.deepcopy(_encode_persisted_domain(_session()))
    payload["fields"]["revision"] = "not-an-int"

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(_envelope(payload), SessionRecord)

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize(
    ("schema", "expected"),
    (
        (2, ErrorCode.STORAGE_VERSION_UNSUPPORTED),
        (0, ErrorCode.STORAGE_INTEGRITY_ERROR),
        (1.0, ErrorCode.STORAGE_INTEGRITY_ERROR),
    ),
)
def test_persisted_schema_version_boundaries(schema: object, expected: ErrorCode) -> None:
    payload = copy.deepcopy(_encode_persisted_domain(_session()))
    payload["schema"] = schema

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(_envelope(payload), SessionRecord)

    assert raised.value.code is expected


def test_persisted_payload_requires_schema() -> None:
    payload = copy.deepcopy(_encode_persisted_domain(_session()))
    payload.pop("schema")

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(_envelope(payload), SessionRecord)

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_unknown_outer_version_and_wire_type_are_unsupported() -> None:
    payload = _encode_persisted_domain(_session())
    future_version = _envelope(payload)
    future_version["v"] = 2
    with pytest.raises(AIError) as version_error:
        _decode_enveloped_domain(future_version, SessionRecord)
    assert version_error.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED

    with pytest.raises(AIError) as type_error:
        _decode_enveloped_domain(
            _envelope(payload, wire_id="future_record"),
            SessionRecord,
        )
    assert type_error.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


def test_known_wire_type_with_wrong_target_is_integrity_error() -> None:
    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(
            _envelope(_encode_persisted_domain(_session())),
            AgentRunRecord,
        )

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_unknown_enum_value_is_unsupported() -> None:
    payload = copy.deepcopy(_encode_persisted_domain(_session()))
    payload["fields"]["status"]["value"] = "FUTURE"

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(_envelope(payload), SessionRecord)

    assert raised.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


def test_persisted_task_node_rejects_unknown_field() -> None:
    node = TaskNode("node", (), input={"key": "value"}, budget_cost=1)
    payload = copy.deepcopy(_encode_persisted_domain(node))
    payload["fields"]["future_metadata"] = {"future": True}

    with pytest.raises(AIError) as error:
        _decode_enveloped_domain(
            _envelope(payload, wire_id=wire_type_id(node)),
            TaskNode,
        )
    assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_persisted_model_interaction_requires_attachment_identifier_field() -> None:
    attachment_id = "a" * 64
    digest = "b" * 64
    interaction = ModelInteractionRecord(
        agent_run_id="run",
        step_index=1,
        model_request_seq=1,
        purpose="agent",
        output_retry_index=None,
        model={"route_id": "default"},
        request_context=ContextProjection(()),
        request_envelope=RuntimePayloadRef(
            StoredPayload.inline_bytes(b"{}"),
            PersistenceDomain.EXECUTION,
        ),
        response_context=None,
        status="CANCELLED",
        error_code=None,
        duration_ns=1,
        usage=None,
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        finished_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attachments=(
            {
                "fact": "accepted",
                "attachment_id": attachment_id,
                "source": "binary",
                "media_type": "image/png",
                "size": 4,
                "digest": digest,
                "content_key": digest,
                "input_identifier": "caller-id",
                "position": 0,
                "call_id": None,
            },
        ),
    )
    payload = copy.deepcopy(_encode_persisted_domain(interaction))
    encoded_attachment = payload["fields"]["attachments"]["$tuple"][0]["$mapping"]
    assert any(pair[0] == "input_identifier" for pair in encoded_attachment)
    payload["fields"]["attachments"]["$tuple"][0]["$mapping"] = [
        pair for pair in encoded_attachment if pair[0] != "input_identifier"
    ]

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(
            _envelope(payload, wire_id="model_interaction"),
            ModelInteractionRecord,
        )
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def _cancelled_interaction() -> ModelInteractionRecord:
    return ModelInteractionRecord(
        agent_run_id="run",
        step_index=1,
        model_request_seq=1,
        purpose="agent",
        output_retry_index=None,
        model={"route_id": "default"},
        request_context=ContextProjection(()),
        request_envelope=RuntimePayloadRef(
            StoredPayload.inline_bytes(b"{}"),
            PersistenceDomain.EXECUTION,
        ),
        response_context=None,
        status="CANCELLED",
        error_code=None,
        duration_ns=1,
        usage=None,
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        finished_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attachments=(),
    )


@pytest.mark.parametrize("field_name", ("started_at", "finished_at"))
def test_persisted_model_interaction_requires_fields_without_defaults(field_name: str) -> None:
    interaction = _cancelled_interaction()
    payload = copy.deepcopy(_encode_persisted_domain(interaction))
    payload["fields"].pop(field_name)

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(
            _envelope(payload, wire_id="model_interaction"),
            ModelInteractionRecord,
        )

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("field_name", ("attachments", "client_requests"))
def test_persisted_model_interaction_uses_declared_defaults(field_name: str) -> None:
    interaction = _cancelled_interaction()
    payload = copy.deepcopy(_encode_persisted_domain(interaction))
    del payload["fields"][field_name]
    assert _decode_enveloped_domain(
        _envelope(payload, wire_id="model_interaction"), ModelInteractionRecord,
    ) == interaction


@pytest.mark.parametrize("field", ("dependency_policy", "failure_policy"))
def test_persisted_task_node_requires_explicit_policy_fields(field: str) -> None:
    payload = copy.deepcopy(_encode_persisted_domain(TaskNode("node")))
    payload["fields"].pop(field)

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(
            _envelope(
                payload,
                wire_id=wire_type_id(TaskNode),
            ),
            TaskNode,
        )

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_persisted_task_node_rejects_the_removed_terminal_wire_id() -> None:
    payload = copy.deepcopy(_encode_persisted_domain(TaskNode("node")))
    payload["$dataclass"] = "task_node_terminal"

    with pytest.raises(AIError) as raised:
        _decode_enveloped_domain(
            _envelope(payload, wire_id=wire_type_id(TaskNode)),
            TaskNode,
        )

    assert raised.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


def test_dynamic_v1_default_uses_the_constructor_factory() -> None:
    stored = datetime(2026, 1, 1, tzinfo=timezone.utc)
    run = AgentRunRecord(agent_run_id="run", started_at=stored)
    payload = _encode_persisted_domain(run)
    assert _decode_enveloped_domain(_envelope(payload, wire_id="agent_run_record"), AgentRunRecord) == run
    payload["fields"].pop("started_at")
    restored = _decode_enveloped_domain(_envelope(payload, wire_id="agent_run_record"), AgentRunRecord)
    assert restored.agent_run_id == run.agent_run_id
    assert isinstance(restored.started_at, datetime) and restored.started_at.utcoffset() is not None


def test_step_persistence_reads_current_payload() -> None:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    run = AgentRunRecord(
        agent_run_id="run",
        agent_conversation_id="conversation",
        parent_agent_run_id=None,
        agent_id="agent",
        metadata={},
        started_at=now,
    )

    current = _decode_step_envelope(
        {
            "v": 1,
            "value": {
                "type": wire_type_id(run),
                "payload": _encode_persisted_domain(run),
            },
        }
    )

    assert current == run
