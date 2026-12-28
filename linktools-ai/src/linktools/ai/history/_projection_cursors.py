#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wire contracts and cutoffs for history projection pagination."""

from __future__ import annotations

import json
from collections.abc import Mapping
from ..core import (
    CursorSigner,
    JsonValue,
    canonical_sha256,
)
from ..errors import AIError, ErrorCode
from ..core import decode_cursor as decode_runtime_cursor
from ..core import encode_cursor as encode_runtime_cursor
from ..execution import UsageReadCutoff
from ..persistence.runs import SESSION_HISTORY_VIEW_V1

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._projection import _HistoryOccurrence, _TraceOccurrence, _InteractionOccurrence


_EXECUTION_HISTORY_PROJECTION_VERSION = 1
_EXECUTION_TRACE_PROJECTION_VERSION = 1
_EXECUTION_TRANSCRIPT_PROJECTION_VERSION = 1
_MODEL_INTERACTION_PROJECTION_VERSION = 1
_ATTACHMENT_FACT_PROJECTION_VERSION = 1


def _execution_filter_digest(
    execution_id: str, projection_version: int, filters: Mapping[str, JsonValue] | None = None
) -> str:
    payload: dict[str, JsonValue] = {
        "execution_id": execution_id,
        "projection_version": projection_version,
    }
    if filters is not None:
        payload["filters"] = dict(filters)
    return canonical_sha256(payload)


def _attachment_fact_filter_digest(execution_id: str) -> str:
    return _execution_filter_digest(execution_id, _ATTACHMENT_FACT_PROJECTION_VERSION)


def _decode_attachment_fact_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    execution_id: str,
    signer: CursorSigner,
) -> tuple[tuple[int, int, str, str, int], tuple[tuple[int, int], ...]] | None:
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind="attachment_facts",
        filter_digest=_attachment_fact_filter_digest(execution_id),
    )
    try:
        value = json.loads(payload.position)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if (
        payload.revision != 0
        or not isinstance(value, dict)
        or set(value) != {"after", "cutoffs"}
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    after = value.get("after")
    raw_cutoffs = value.get("cutoffs")
    if (
        not isinstance(after, list)
        or len(after) != 5
        or any(isinstance(after[index], bool) or not isinstance(after[index], int)
               or after[index] < 0 for index in (0, 1, 4))
        or not isinstance(after[2], str)
        or after[2] not in {"accepted", "included_in_request"}
        or not isinstance(after[3], str)
        or len(after[3]) != 64
        or any(character not in "0123456789abcdef" for character in after[3])
        or (after[0] == 0) != (after[1] == 0)
        or after[0] == 0 and after[2] != "accepted"
        or not isinstance(raw_cutoffs, list)
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    cutoffs: list[tuple[int, int]] = []
    previous = 0
    for raw in raw_cutoffs:
        if (
            not isinstance(raw, list)
            or len(raw) != 2
            or isinstance(raw[0], bool)
            or not isinstance(raw[0], int)
            or raw[0] < 1
            or raw[0] <= previous
            or isinstance(raw[1], bool)
            or not isinstance(raw[1], int)
            or raw[1] < 0
        ):
            raise AIError(ErrorCode.CURSOR_INVALID)
        cutoffs.append((raw[0], raw[1]))
        previous = raw[0]
    if after[0] and after[1] > dict(cutoffs).get(after[0], 0):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return (after[0], after[1], after[2], after[3], after[4]), tuple(cutoffs)


def _attachment_fact_cursor(
    tenant_id: str,
    execution_id: str,
    after: tuple[int, int, str, str, int],
    cutoffs: tuple[tuple[int, int], ...],
    signer: CursorSigner,
) -> str:
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind="attachment_facts",
        filter_digest=_attachment_fact_filter_digest(execution_id),
        position=json.dumps(
            {
                "after": list(after),
                "cutoffs": [list(value) for value in cutoffs],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )


def _model_interaction_filter_digest(
    execution_id: str, filters: Mapping[str, JsonValue] | None = None,
) -> str:
    return _execution_filter_digest(execution_id, _MODEL_INTERACTION_PROJECTION_VERSION, filters)


def _normalize_usage_cutoffs(
    value: "tuple[UsageReadCutoff, ...] | None",
) -> "tuple[UsageReadCutoff, ...] | None":
    if value is None:
        return None
    try:
        normalized = tuple(
            sorted(
                value,
                key=lambda item: (item.execution_id, item.agent_run_seq),
            )
        )
    except (AttributeError, TypeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if (
        any(not isinstance(item, UsageReadCutoff) for item in normalized)
        or len({(item.execution_id, item.agent_run_seq) for item in normalized})
        != len(normalized)
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return normalized


def _decode_model_interaction_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    execution_id: str,
    signer: CursorSigner,
    filters: Mapping[str, JsonValue] | None = None,
) -> "tuple[tuple[str, int, int], tuple[UsageReadCutoff, ...]] | None":
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind="model_interactions",
        filter_digest=_model_interaction_filter_digest(execution_id, filters),
    )
    try:
        value = json.loads(payload.position)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if (
        payload.revision != 0
        or not isinstance(value, Mapping)
        or set(value) != {"position", "cutoffs"}
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    coordinate = value["position"]
    raw_cutoffs = value["cutoffs"]
    if (
        not isinstance(coordinate, list)
        or len(coordinate) != 3
        or not isinstance(coordinate[0], str)
        or not coordinate[0]
        or isinstance(coordinate[1], bool)
        or not isinstance(coordinate[1], int)
        or coordinate[1] < 1
        or isinstance(coordinate[2], bool)
        or not isinstance(coordinate[2], int)
        or coordinate[2] < 1
        or not isinstance(raw_cutoffs, list)
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    cutoffs: list[UsageReadCutoff] = []
    for raw in raw_cutoffs:
        if (
            not isinstance(raw, list)
            or len(raw) != 3
            or not isinstance(raw[0], str)
            or not raw[0]
            or isinstance(raw[1], bool)
            or not isinstance(raw[1], int)
            or raw[1] < 1
            or isinstance(raw[2], bool)
            or not isinstance(raw[2], int)
            or raw[2] < 0
        ):
            raise AIError(ErrorCode.CURSOR_INVALID)
        cutoffs.append(UsageReadCutoff(raw[0], raw[1], raw[2]))
    normalized = _normalize_usage_cutoffs(tuple(cutoffs))
    if normalized is None:
        raise AIError(ErrorCode.CURSOR_INVALID)
    return (coordinate[0], coordinate[1], coordinate[2]), normalized


def _model_interaction_cursor(
    tenant_id: str,
    execution_id: str,
    occurrence: _InteractionOccurrence,
    cutoffs: tuple[UsageReadCutoff, ...],
    signer: CursorSigner,
    filters: Mapping[str, JsonValue] | None = None,
) -> str:
    normalized = _normalize_usage_cutoffs(cutoffs)
    if normalized is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "history_model_interaction_cursor", "reason": "model_interaction_cursor_position_invalid"},
        )
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind="model_interactions",
        filter_digest=_model_interaction_filter_digest(execution_id, filters),
        position=json.dumps(
            {
                "position": [
                    occurrence.source_execution_id,
                    occurrence.agent_run_seq,
                    occurrence.interaction.model_request_seq,
                ],
                "cutoffs": [
                    [
                        value.execution_id,
                        value.agent_run_seq,
                        value.model_request_seq,
                    ]
                    for value in normalized
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )


def _decode_position(position: str, size: int) -> list[object]:
    try:
        value = json.loads(position)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if not isinstance(value, list) or len(value) != size:
        raise AIError(ErrorCode.CURSOR_INVALID)
    return value


def _decode_history_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    execution_id: str,
    signer: CursorSigner,
    filters: Mapping[str, JsonValue] | None = None,
) -> "tuple[tuple[str, int, int, int], tuple[tuple[str, int, int, int, tuple[str, ...]], ...]] | None":
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind="execution_history",
        filter_digest=_execution_filter_digest(
            execution_id, _EXECUTION_HISTORY_PROJECTION_VERSION, filters
        ),
    )
    try:
        value = json.loads(payload.position)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if (
        payload.revision != 0
        or not isinstance(value, Mapping)
        or set(value) != {"position", "cutoffs"}
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    coordinate = value["position"]
    raw_cutoffs = value["cutoffs"]
    if (
        not isinstance(coordinate, list)
        or len(coordinate) != 4
        or not isinstance(coordinate[0], str)
        or not coordinate[0]
        or isinstance(coordinate[1], bool)
        or not isinstance(coordinate[1], int)
        or coordinate[1] < 1
        or isinstance(coordinate[2], bool)
        or not isinstance(coordinate[2], int)
        or coordinate[2] < 0
        or isinstance(coordinate[3], bool)
        or not isinstance(coordinate[3], int)
        or coordinate[3] < 0
        or not isinstance(raw_cutoffs, list)
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    cutoffs: list[tuple[str, int, int, int, tuple[str, ...]]] = []
    for raw in raw_cutoffs:
        if (
            not isinstance(raw, list)
            or len(raw) != 5
            or not isinstance(raw[0], str)
            or not raw[0]
            or isinstance(raw[1], bool)
            or not isinstance(raw[1], int)
            or raw[1] < 1
            or isinstance(raw[2], bool)
            or not isinstance(raw[2], int)
            or raw[2] < 0
            or isinstance(raw[3], bool)
            or not isinstance(raw[3], int)
            or raw[3] < 0
            or not isinstance(raw[4], list)
            or any(not isinstance(key, str) or not key for key in raw[4])
            or len(set(raw[4])) != len(raw[4])
        ):
            raise AIError(ErrorCode.CURSOR_INVALID)
        cutoffs.append((raw[0], raw[1], raw[2], raw[3], tuple(raw[4])))
    normalized = tuple(sorted(cutoffs, key=lambda item: (item[0], item[1])))
    if len({(item[0], item[1]) for item in normalized}) != len(normalized):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return (
        (coordinate[0], coordinate[1], coordinate[2], coordinate[3]),
        normalized,
    )


def _history_cursor(
    tenant_id: str,
    execution_id: str,
    occurrence: _HistoryOccurrence,
    cutoffs: tuple[tuple[str, int, int, int, tuple[str, ...]], ...],
    signer: CursorSigner,
    filters: Mapping[str, JsonValue] | None = None,
) -> str:
    normalized = tuple(sorted(cutoffs, key=lambda item: (item[0], item[1])))
    if len({(item[0], item[1]) for item in normalized}) != len(normalized):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "history_history_cursor", "reason": "history_cursor_source_duplicate"},
        )
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind="execution_history",
        filter_digest=_execution_filter_digest(
            execution_id, _EXECUTION_HISTORY_PROJECTION_VERSION, filters
        ),
        position=json.dumps(
            {
                "position": [
                    occurrence.source_execution_id,
                    occurrence.agent_run_seq,
                    occurrence.message_index,
                    occurrence.item_offset,
                ],
                "cutoffs": [list(item) for item in normalized],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )


def _decode_trace_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    execution_id: str,
    signer: CursorSigner,
    filters: Mapping[str, JsonValue] | None = None,
) -> "tuple[tuple[str, int, int], tuple[tuple[str, int, int], ...]] | None":
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind="execution_trace",
        filter_digest=_execution_filter_digest(
            execution_id, _EXECUTION_TRACE_PROJECTION_VERSION, filters
        ),
    )
    try:
        value = json.loads(payload.position)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if (
        payload.revision != 0
        or not isinstance(value, Mapping)
        or set(value) != {"position", "cutoffs"}
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    coordinate = value["position"]
    raw_cutoffs = value["cutoffs"]
    if (
        not isinstance(coordinate, list)
        or len(coordinate) != 3
        or not isinstance(coordinate[0], str)
        or not coordinate[0]
        or isinstance(coordinate[1], bool)
        or not isinstance(coordinate[1], int)
        or coordinate[1] < 1
        or isinstance(coordinate[2], bool)
        or not isinstance(coordinate[2], int)
        or coordinate[2] < 1
        or not isinstance(raw_cutoffs, list)
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    cutoffs: list[tuple[str, int, int]] = []
    for raw in raw_cutoffs:
        if (
            not isinstance(raw, list)
            or len(raw) != 3
            or not isinstance(raw[0], str)
            or not raw[0]
            or isinstance(raw[1], bool)
            or not isinstance(raw[1], int)
            or raw[1] < 1
            or isinstance(raw[2], bool)
            or not isinstance(raw[2], int)
            or raw[2] < 0
        ):
            raise AIError(ErrorCode.CURSOR_INVALID)
        cutoffs.append((raw[0], raw[1], raw[2]))
    normalized = tuple(sorted(cutoffs, key=lambda item: (item[0], item[1])))
    if len({(item[0], item[1]) for item in normalized}) != len(normalized):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return (coordinate[0], coordinate[1], coordinate[2]), normalized


def _trace_cursor(
    tenant_id: str,
    execution_id: str,
    occurrence: _TraceOccurrence,
    cutoffs: tuple[tuple[str, int, int], ...],
    signer: CursorSigner,
    filters: Mapping[str, JsonValue] | None = None,
) -> str:
    normalized = tuple(sorted(cutoffs, key=lambda item: (item[0], item[1])))
    if len({(item[0], item[1]) for item in normalized}) != len(normalized):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "history_trace_cursor", "reason": "trace_cursor_source_duplicate"},
        )
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind="execution_trace",
        filter_digest=_execution_filter_digest(
            execution_id, _EXECUTION_TRACE_PROJECTION_VERSION, filters
        ),
        position=json.dumps(
            {
                "position": [
                    occurrence.source_execution_id,
                    occurrence.agent_run_seq,
                    occurrence.step_event_seq,
                ],
                "cutoffs": [list(item) for item in normalized],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ),
    )


def _decode_transcript_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    execution_id: str,
    signer: CursorSigner,
) -> "tuple[str, int, int, int, int, tuple[str, ...]] | None":
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind="execution_transcript",
        filter_digest=_execution_filter_digest(
            execution_id, _EXECUTION_TRANSCRIPT_PROJECTION_VERSION
        ),
    )
    coordinate = _decode_position(payload.position, 6)
    if (
        payload.revision != 0
        or not isinstance(coordinate[0], str)
        or not coordinate[0]
        or isinstance(coordinate[1], bool)
        or not isinstance(coordinate[1], int)
        or coordinate[1] < 1
        or isinstance(coordinate[2], bool)
        or not isinstance(coordinate[2], int)
        or coordinate[2] < 0
        or isinstance(coordinate[3], bool)
        or not isinstance(coordinate[3], int)
        or coordinate[3] < 0
        or coordinate[3] > coordinate[2]
        or isinstance(coordinate[4], bool)
        or not isinstance(coordinate[4], int)
        or coordinate[4] < 0
        or not isinstance(coordinate[5], list)
        or any(not isinstance(key, str) or not key for key in coordinate[5])
        or len(set(coordinate[5])) != len(coordinate[5])
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return (
        coordinate[0],
        coordinate[1],
        coordinate[2],
        coordinate[3],
        coordinate[4],
        tuple(coordinate[5]),
    )


def _transcript_cursor(
    tenant_id: str,
    execution_id: str,
    agent_run_id: str,
    agent_run_seq: int,
    high_water: int,
    message_index: int,
    item_offset: int,
    signer: CursorSigner,
    tail_keys: tuple[str, ...],
) -> str:
    if (
        not agent_run_id
        or agent_run_seq < 1
        or high_water < 0
        or message_index < 0
        or message_index > high_water
        or item_offset < 0
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "history_transcript_cursor", "reason": "transcript_cursor_position_invalid"},
        )
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind="execution_transcript",
        filter_digest=_execution_filter_digest(
            execution_id, _EXECUTION_TRANSCRIPT_PROJECTION_VERSION
        ),
        position=json.dumps(
            [
                agent_run_id,
                agent_run_seq,
                high_water,
                message_index,
                item_offset,
                list(tail_keys),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def _session_history_filter_digest(session_id: str) -> str:
    return canonical_sha256(
        {
            "session_id": session_id,
            "projection_version": SESSION_HISTORY_VIEW_V1,
        }
    )


def _decode_session_history_cursor(
    cursor: str,
    tenant_id: str,
    session_id: str,
    signer: CursorSigner,
) -> tuple[str, int | None, int, int]:
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind="session_history",
        filter_digest=_session_history_filter_digest(session_id),
    )
    try:
        coordinate = json.loads(payload.position)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if not isinstance(coordinate, list) or len(coordinate) not in {3, 4}:
        raise AIError(ErrorCode.CURSOR_INVALID)
    if len(coordinate) == 3:
        history_id, message_index, item_offset = coordinate
        high_water = None
    else:
        history_id, high_water, message_index, item_offset = coordinate
    if (
        payload.revision != 0
        or not isinstance(history_id, str)
        or not history_id
        or high_water is not None
        and (
            isinstance(high_water, bool)
            or not isinstance(high_water, int)
            or high_water < 0
        )
        or isinstance(message_index, bool)
        or not isinstance(message_index, int)
        or message_index < 0
        or isinstance(item_offset, bool)
        or not isinstance(item_offset, int)
        or item_offset < 0
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return history_id, high_water, message_index, item_offset


def _session_history_cursor(
    tenant_id: str,
    session_id: str,
    history_id: str,
    high_water: int,
    next_message_index: int,
    intra_message_item_offset: int,
    signer: CursorSigner,
) -> str:
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind="session_history",
        filter_digest=_session_history_filter_digest(session_id),
        position=json.dumps(
            [
                history_id,
                high_water,
                next_message_index,
                intra_message_item_offset,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )
