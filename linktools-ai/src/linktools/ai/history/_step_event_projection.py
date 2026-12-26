#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project step-event facts into trace rows and history associations."""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from ..capability import TOOL_MCP_SELECTOR_METADATA_KEY
from ..core import JsonValue
from ..errors import AIError, ErrorCode
from ..execution import ExecutionRecord, ExecutionTraceItem, ExecutionView
from ..model.messages import (
    DELEGATE_CALL_METADATA_KEY,
    DELEGATE_RESULT_METADATA_KEY,
    TOOL_DELIVERY_METADATA_KEY,
    delegate_result_summary,
)
from ..observe.journal import (
    DURATION_NS_METADATA_KEY,
    MESSAGE_SEQ_METADATA_KEY,
    MODEL_REQUEST_SEQ_METADATA_KEY,
    MODEL_USAGE_CACHE_READ_METADATA_KEY,
    MODEL_USAGE_CACHE_WRITE_METADATA_KEY,
    MODEL_USAGE_INPUT_METADATA_KEY,
    MODEL_USAGE_OUTPUT_METADATA_KEY,
    OBSERVATION_ID_METADATA_KEY,
    OUTPUT_RETRY_INDEX_METADATA_KEY,
    REPLAYED_TOOL_CALL_INDICES_METADATA_KEY,
    REQUEST_PURPOSE_METADATA_KEY,
)
from ..persistence.runs import StepEvent, TOOL_ERROR_CODE_METADATA_KEY
from ..spec import mcp_model_tool_identity


def project_trace_item(
    record: ExecutionRecord | ExecutionView,
    agent_run_seq: int,
    depth: int,
    ordinal: int,
    event: StepEvent,
) -> "ExecutionTraceItem | None":
    payload = project_trace_payload(event, agent_run_seq=agent_run_seq, depth=depth)
    if payload is None:
        return None
    if depth > 0:
        payload["child_execution_id"] = record.execution_id
    return ExecutionTraceItem(record.execution_id, ordinal + 1, payload)


def project_trace_payload(event: StepEvent, *, agent_run_seq: int, depth: int) -> dict[str, JsonValue] | None:
    """Project existing safe trace metadata without an Execution owner."""
    mapping = {
        "MODEL_REQUEST_STARTED": ("MODEL_REQUEST", "STARTED"),
        "MODEL_REQUEST_SUCCEEDED": ("MODEL_RESPONSE", "SUCCEEDED"),
        "MODEL_REQUEST_FAILED": ("MODEL_RESPONSE", "FAILED"),
        "MODEL_REQUEST_CANCELLED": ("MODEL_RESPONSE", "CANCELLED"),
        "TOOL_CALL_STARTED": ("TOOL_CALL", "STARTED"),
        "TOOL_CALL_SUCCEEDED": ("TOOL_RESULT", "SUCCEEDED"),
        "TOOL_CALL_FAILED": ("TOOL_ERROR", "FAILED"),
    }
    value = mapping.get(event.event_type)
    if value is None:
        return None
    kind, status = value
    tool_error_code = event.metadata.get(TOOL_ERROR_CODE_METADATA_KEY)
    if event.event_type == "TOOL_CALL_FAILED" and tool_error_code == ErrorCode.TOOL_EFFECT_UNKNOWN.value:
        status = "EFFECT_UNKNOWN"
    payload = {
        "kind": kind,
        "status": status,
        "step_index": event.step_index,
        "agent_run_seq": agent_run_seq,
        "scope": "root" if depth == 0 else "subagent",
        "depth": depth,
        "occurred_at": event_timestamp(event).isoformat(),
    }
    if event.event_type.startswith("TOOL_CALL_") and (selector := mcp_model_tool_identity(
        event.tool_name, event.metadata.get(TOOL_MCP_SELECTOR_METADATA_KEY),
    )) is not None:
        payload["mcp_selector"] = selector
    if event.event_type == "TOOL_CALL_STARTED" and event.metadata.get(DELEGATE_CALL_METADATA_KEY) == "true":
        payload["delegate_call"] = True
    if event.event_type == "TOOL_CALL_SUCCEEDED" and (delivery := event.metadata.get(TOOL_DELIVERY_METADATA_KEY)) is not None:
        payload["tool_delivery"] = delivery
    if (event.event_type in {"TOOL_CALL_SUCCEEDED", "TOOL_CALL_FAILED"}
            and (delegate_result := delegate_result_summary(event.metadata.get(DELEGATE_RESULT_METADATA_KEY))) is not None):
        payload["delegate_result"] = delegate_result
    if event.event_type == "TOOL_CALL_FAILED" and tool_error_code is not None:
        payload["error_code"] = tool_error_code
    observation_id = event.metadata.get(OBSERVATION_ID_METADATA_KEY)
    if observation_id is not None:
        payload["observation_id"] = observation_id
    duration_ns = event.metadata.get(DURATION_NS_METADATA_KEY)
    if duration_ns is not None:
        if not duration_ns.isdigit():
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "history_trace_payload", "reason": "trace_duration_invalid"},
            )
        payload["duration_ns"] = int(duration_ns)
        payload["duration_ms"] = payload["duration_ns"] / 1_000_000
    message_seq = event.metadata.get(MESSAGE_SEQ_METADATA_KEY)
    if message_seq is not None:
        if event.event_type != "MODEL_REQUEST_SUCCEEDED" or not message_seq.isdigit() or int(message_seq) < 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "history_trace_payload", "reason": "trace_response_message_sequence_invalid"},
            )
        payload["message_seq"] = int(message_seq)
    model_request_seq = event_model_request_seq(event)
    request_purpose = event.metadata.get(REQUEST_PURPOSE_METADATA_KEY)
    if request_purpose is not None:
        payload["purpose"] = request_purpose
    if model_request_seq is not None:
        payload["model_request_seq"] = model_request_seq
    retry_value = event.metadata.get(OUTPUT_RETRY_INDEX_METADATA_KEY)
    if retry_value is not None:
        if not retry_value.isdigit() or int(retry_value) < 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "history_trace_payload", "reason": "trace_retry_count_invalid"},
            )
        payload["output_retry_index"] = int(retry_value)
    if kind == "MODEL_RESPONSE":
        payload["token_usage"] = (
            _model_token_usage(event) if status == "SUCCEEDED" else None
        )
    if event.agent_id is not None:
        payload["agent_id"] = event.agent_id
    if event.tool_call_id is not None:
        payload["tool_call_id"] = event.tool_call_id
    if event.tool_name is not None:
        payload["tool_name"] = event.tool_name
    return payload


def request_associations(
    events: Sequence[StepEvent],
) -> tuple[dict[int, int], dict[int, int], dict[int, tuple[int, ...]]]:
    responses: dict[int, int] = {}
    steps: dict[int, int] = {}
    replayed_parts: dict[int, tuple[int, ...]] = {}
    for event in events:
        if not event.event_type.startswith("MODEL_REQUEST_"):
            continue
        request = event_model_request_seq(event)
        raw_replays = event.metadata.get(REPLAYED_TOOL_CALL_INDICES_METADATA_KEY)
        if raw_replays is not None and (
            event.event_type != "MODEL_REQUEST_SUCCEEDED" or request is None
            or MESSAGE_SEQ_METADATA_KEY not in event.metadata
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_history_associations", "reason": "replayed_tool_call_without_successful_model_response"},
            )
        if request is None:
            continue
        if request in steps and steps[request] != event.step_index:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_history_associations", "reason": "model_request_step_mismatch"},
            )
        steps[request] = event.step_index
        raw = event.metadata.get(MESSAGE_SEQ_METADATA_KEY)
        if raw is None:
            continue
        if event.event_type != "MODEL_REQUEST_SUCCEEDED" or not raw.isdigit() or int(raw) < 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_history_associations", "reason": "model_response_message_sequence_invalid"},
            )
        message = int(raw)
        if message in responses and responses[message] != request:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_history_associations", "reason": "model_response_linked_to_multiple_requests"},
            )
        responses[message] = request
        if raw_replays is not None:
            try:
                indices = json.loads(raw_replays)
            except (TypeError, ValueError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "model_history_associations", "reason": "replayed_tool_indices_encoding_invalid"},
                ) from error
            if (not isinstance(indices, list)
                    or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices)
                    or indices != sorted(set(indices))):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "model_history_associations", "reason": "replayed_tool_indices_invalid"},
                )
            frozen = tuple(indices)
            if message in replayed_parts and replayed_parts[message] != frozen:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "model_history_associations", "reason": "replayed_tool_indices_mismatch"},
                )
            replayed_parts[message] = frozen
    return responses, steps, replayed_parts


def event_model_request_seq(event: StepEvent) -> "int | None":
    raw = event.metadata.get(MODEL_REQUEST_SEQ_METADATA_KEY)
    if raw is None:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "history_event_model_request_seq", "reason": "event_model_request_sequence_invalid"},
        )
    return int(raw)


def _model_token_usage(event: StepEvent) -> "dict[str, JsonValue] | None":
    metadata = event.metadata
    values = {
        "input_tokens": MODEL_USAGE_INPUT_METADATA_KEY,
        "output_tokens": MODEL_USAGE_OUTPUT_METADATA_KEY,
        "cache_read_tokens": MODEL_USAGE_CACHE_READ_METADATA_KEY,
        "cache_write_tokens": MODEL_USAGE_CACHE_WRITE_METADATA_KEY,
    }
    usage = {
        name: value
        for name, key in values.items()
        if (value := _metadata_token(metadata, key)) is not None
    }
    return usage or None


def _metadata_token(
    metadata: Mapping[str, str],
    key: str,
) -> "int | None":
    raw = metadata.get(key)
    if raw is None:
        return None
    if not raw.isdigit():
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "history_metadata_token", "reason": "metadata_token_not_numeric"},
        )
    return int(raw)


def event_timestamp(event: StepEvent) -> datetime:
    return event.timestamp.astimezone(timezone.utc)


__all__ = [
    "project_trace_item", "project_trace_payload", "request_associations",
    "event_model_request_seq", "event_timestamp",
]
