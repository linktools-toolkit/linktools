#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Boundary size and identifier validation shared by Entries and Services."""

import unicodedata
from enum import Enum

from ..errors import AIError, ErrorCode
from ._json import JsonValue, canonical_json_bytes, normalize_json_value


PERSISTENCE_NAMESPACE_MAX_BYTES = 64
TENANT_ID_MAX_BYTES = 64
AGENT_RUN_ID_MAX_BYTES = 64
LEASE_OWNER_MAX_BYTES = 64
RESOURCE_ID_MAX_BYTES = 128
TOOL_OPERATION_ID_MAX_BYTES = 64
EXECUTION_ID_MAX_BYTES = 64
EXECUTION_REQUEST_KEY_MAX_BYTES = 64
SESSION_ID_MAX_BYTES = 64
TASK_GRAPH_ID_MAX_BYTES = 64
SESSION_REQUEST_KEY_MAX_BYTES = 64


def validate_tenant_id(value: str) -> str:
    return _text(value, TENANT_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_persistence_namespace(value: str) -> str:
    return _text(value, PERSISTENCE_NAMESPACE_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_asset_namespace(value: str) -> str:
    return _text(value, 128, ErrorCode.REQUEST_FIELD_INVALID)


def validate_memory_scope(value: str) -> str:
    return _text(value, 128, ErrorCode.REQUEST_FIELD_INVALID)


def validate_asset_kind(value: str) -> str:
    return _text(value, 128, ErrorCode.REQUEST_FIELD_INVALID)


def validate_capability_id(value: str) -> str:
    """Validate a nonblank capability identity of at most 128 UTF-8 bytes."""
    if not isinstance(value, str) or not value.strip():
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
    try:
        if len(value.encode("utf-8")) > 128:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
    except UnicodeEncodeError as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={}) from error
    return value


def validate_capability_revision(value: int) -> int:
    """Validate a capability's positive signed-64-bit behavior revision."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 9223372036854775807:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
    return value


def validate_capability_write_key(value: str) -> str:
    """Keep an exact nonempty write key of at most 128 UTF-8 bytes."""
    if not isinstance(value, str) or not value:
        raise AIError(ErrorCode.IDEMPOTENCY_KEY_INVALID, safe_details={})
    try:
        if len(value.encode("utf-8")) > 128:
            raise AIError(ErrorCode.IDEMPOTENCY_KEY_INVALID, safe_details={})
    except UnicodeEncodeError as error:
        raise AIError(ErrorCode.IDEMPOTENCY_KEY_INVALID, safe_details={}) from error
    return value


def validate_capability_provider(value: str) -> str:
    return _text(value, 128, ErrorCode.REQUEST_FIELD_INVALID)


def validate_principal_kind(value: str) -> str:
    return _text(value, 64, ErrorCode.REQUEST_FIELD_INVALID)


def validate_lease_owner(value: str) -> str:
    return _text(value, LEASE_OWNER_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_lease_seconds(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 3600:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
    return value


def validate_principal_id(value: str) -> str:
    return _text(value, 128, ErrorCode.REQUEST_FIELD_INVALID)


def validate_agent_run_id(value: str) -> str:
    """Validate an internal agent run identifier before storage."""
    return _text(value, AGENT_RUN_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_resource_id(value: str) -> str:
    """Validate an exact resource identity of at most 128 UTF-8 bytes."""
    return _text(value, RESOURCE_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_tool_operation_id(value: str) -> str:
    """Validate the internal effect identity, not the provider's tool call ID."""
    return _text(value, TOOL_OPERATION_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_execution_id(value: str) -> str:
    return _text(value, EXECUTION_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_execution_request_key(value: str) -> str:
    return _text(value, EXECUTION_REQUEST_KEY_MAX_BYTES, ErrorCode.IDEMPOTENCY_KEY_INVALID)


def validate_session_id(value: str) -> str:
    """Validate a session identifier within the SQL address budget."""
    try:
        return _text(value, SESSION_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)
    except AIError as error:
        raise AIError(error.code, safe_details={
            "field": "session_id", "reason": "session_id_invalid", "max_bytes": SESSION_ID_MAX_BYTES,
        }) from error


def validate_task_graph_id(value: str) -> str:
    """Validate an exact local Task Graph address of at most 64 UTF-8 bytes."""
    return _text(value, TASK_GRAPH_ID_MAX_BYTES, ErrorCode.REQUEST_FIELD_INVALID)


def validate_session_request_key(value: str) -> str:
    """Validate a caller-supplied key scoped to one native session."""
    return _text(value, SESSION_REQUEST_KEY_MAX_BYTES, ErrorCode.IDEMPOTENCY_KEY_INVALID)


def validate_idempotency_key(value: str) -> str:
    return _text(value, 128, ErrorCode.IDEMPOTENCY_KEY_INVALID)


def validate_logical_id(value: str) -> str:
    """Validate an exact Agent or Skill identity without normalizing it."""
    if not isinstance(value, str):
        raise TypeError("logical id must be a string")
    if not value or len(value) > 64:
        raise ValueError("logical id must contain 1..64 characters")
    if value != value.strip() or any(
        unicodedata.category(character) == "Cc"
        or character in {"\\", "*"}
        for character in value
    ):
        raise ValueError("logical id contains a reserved character")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise ValueError("logical id must be valid UTF-8") from error
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("logical id contains an invalid path segment")
    return value


def validate_agent_id(value: str) -> str:
    try:
        return validate_logical_id(value)
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.AGENT_ID_INVALID, safe_details={}) from error


def validate_user_prompt(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > 1024 * 1024:
        raise AIError(ErrorCode.PROMPT_TOO_LARGE, safe_details={})
    return value


def validate_external_payload(value: JsonValue) -> JsonValue:
    normalized = normalize_json_value(value)
    if len(canonical_json_bytes(normalized)) > 4 * 1024 * 1024:
        raise AIError(ErrorCode.EXTERNAL_RESULT_TOO_LARGE, safe_details={})
    return normalized


def validate_tool_arguments(value: JsonValue) -> JsonValue:
    normalized = normalize_json_value(value)
    if len(canonical_json_bytes(normalized)) > 1024 * 1024:
        raise AIError(ErrorCode.TOOL_ARGUMENTS_TOO_LARGE, safe_details={})
    return normalized


def validate_observation_payload(value: JsonValue) -> JsonValue:
    normalized = normalize_json_value(value)
    if len(canonical_json_bytes(normalized)) > 1024 * 1024:
        raise AIError(ErrorCode.OBSERVATION_PAYLOAD_TOO_LARGE, safe_details={})
    return normalized


def validate_page_limit(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 200:
        raise AIError(ErrorCode.PAGE_LIMIT_INVALID, safe_details={})
    return value


def validate_shell_timeout(value: int) -> int:
    if value < 1 or value > 900:
        raise AIError(ErrorCode.TOOL_TIMEOUT_INVALID, safe_details={})
    return value


def validate_enum(value: str, enum_type: type[Enum]) -> str:
    try:
        enum_type(value)
    except ValueError as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={}) from error
    return value


def _text(value: str, maximum: int, code: ErrorCode) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(unicodedata.category(character) == "Cc" for character in value)
    ):
        raise AIError(code, safe_details={})
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise AIError(code, safe_details={}) from error
    if size > maximum:
        raise AIError(code, safe_details={})
    return value


__all__ = [
    "AGENT_RUN_ID_MAX_BYTES",
    "validate_agent_run_id",
    "LEASE_OWNER_MAX_BYTES",
    "RESOURCE_ID_MAX_BYTES",
    "TOOL_OPERATION_ID_MAX_BYTES",
    "EXECUTION_ID_MAX_BYTES",
    "EXECUTION_REQUEST_KEY_MAX_BYTES",
    "SESSION_ID_MAX_BYTES",
    "TASK_GRAPH_ID_MAX_BYTES",
    "SESSION_REQUEST_KEY_MAX_BYTES",
    "validate_agent_id",
    "validate_logical_id",
    "validate_asset_kind",
    "validate_asset_namespace",
    "validate_capability_id",
    "validate_capability_revision",
    "validate_capability_write_key",
    "validate_capability_provider",
    "validate_enum",
    "validate_external_payload",
    "validate_idempotency_key",
    "validate_execution_id",
    "validate_execution_request_key",
    "validate_lease_owner",
    "validate_lease_seconds",
    "validate_memory_scope",
    "validate_observation_payload",
    "validate_page_limit",
    "validate_persistence_namespace",
    "validate_principal_id",
    "validate_principal_kind",
    "validate_resource_id",
    "validate_session_id",
    "validate_task_graph_id",
    "validate_session_request_key",
    "validate_shell_timeout",
    "validate_tenant_id",
    "validate_tool_arguments",
    "validate_tool_operation_id",
    "validate_user_prompt",
]
