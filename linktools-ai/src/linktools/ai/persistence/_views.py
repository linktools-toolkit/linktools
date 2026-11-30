#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Frozen pure projections for persisted transcript view coordinates."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import cast

from pydantic_ai import ModelMessagesTypeAdapter
from pydantic_ai.messages import (
    AudioUrl,
    BinaryContent,
    CachePoint,
    DocumentUrl,
    FileUrl,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
    VideoUrl,
)

from ..core import JsonValue, normalize_json_value
from ..errors import AIError, ErrorCode
from ..model import ReferencedContent
from ..session import SessionHistoryItem

SESSION_HISTORY_VIEW_V1 = 1
EXECUTION_TRANSCRIPT_VIEW_V1 = 1


def project_session_history_message(
    message: ModelMessage,
) -> tuple[SessionHistoryItem, ...]:
    """Project one message into the frozen Session history view."""
    values: list[SessionHistoryItem] = []
    for item_kind, content, tool_name, tool_call_id in _projected_parts(message):
        values.append(
            SessionHistoryItem(
                len(values) + 1,
                item_kind,
                content,
                tool_name,
                tool_call_id,
            )
        )
    return tuple(values)


def count_session_history_items(messages: Sequence[ModelMessage]) -> int:
    """Count items emitted by the frozen Session history view."""
    return sum(len(_projected_parts(message)) for message in messages)


def project_execution_transcript_message(message: ModelMessage) -> tuple[str, ...]:
    """Project one canonical message into the execution transcript view."""
    if isinstance(message, ModelRequest):
        values: list[str] = []
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                if isinstance(part.content, str):
                    if part.content:
                        values.append(part.content)
                else:
                    for item in part.content:
                        if isinstance(item, str):
                            if item:
                                values.append(item)
                        elif isinstance(item, TextContent) and item.content:
                            values.append(item.content)
        return tuple(values)
    if isinstance(message, ModelResponse):
        return tuple(
            part.content
            for part in message.parts
            if isinstance(part, TextPart) and part.content
        )
    return ()


def count_execution_transcript_items(messages: Sequence[ModelMessage]) -> int:
    """Count items emitted by the frozen execution transcript view."""
    return sum(len(project_execution_transcript_message(message)) for message in messages)


def _projected_parts(
    message: ModelMessage,
) -> tuple[tuple[str, JsonValue, str | None, str | None], ...]:
    serialized = _serialized_parts(message)
    raw_parts = tuple(message.parts)
    if len(serialized) != len(raw_parts):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "views", "reason": "projected_part_count_mismatch"},
        )
    values: list[tuple[str, JsonValue, str | None, str | None]] = []
    if isinstance(message, ModelRequest) and message.instructions is not None:
        values.append(("instructions", message.instructions, None, None))
    for part, payload in zip(raw_parts, serialized, strict=True):
        if isinstance(part, SystemPromptPart):
            values.append(("system", _payload_content(payload), None, None))
            continue
        if isinstance(part, UserPromptPart):
            values.append(("user", _user_content(part, payload), None, None))
            continue
        if isinstance(part, ToolReturnPart):
            values.append(
                (
                    "tool_result",
                    _tool_content(part, payload),
                    part.tool_name,
                    part.tool_call_id,
                )
            )
            continue
        if isinstance(part, TextPart):
            values.append(("assistant", part.content, None, None))
            continue
        if isinstance(part, ThinkingPart):
            values.append(("thinking", part.content, None, None))
            continue
        if isinstance(part, ToolCallPart):
            values.append(
                (
                    "tool_call",
                    normalize_json_value(part.args_as_dict()),
                    part.tool_name,
                    part.tool_call_id,
                )
            )
            continue
        values.append(
            (
                _part_kind(part, payload),
                payload,
                _optional_string(getattr(part, "tool_name", None)),
                _optional_string(getattr(part, "tool_call_id", None)),
            )
        )
    return tuple(values)


def _serialized_parts(message: ModelMessage) -> tuple[dict[str, JsonValue], ...]:
    try:
        value = ModelMessagesTypeAdapter.dump_python([message], mode="json")
        normalized = normalize_json_value(value)
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "views", "reason": "serialized_message_invalid"},
        ) from error
    if (
        not isinstance(normalized, list)
        or len(normalized) != 1
        or not isinstance(normalized[0], Mapping)
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "views", "reason": "normalized_message_shape_invalid"},
        )
    parts = normalized[0].get("parts")
    if not isinstance(parts, list) or any(not isinstance(part, Mapping) for part in parts):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "views", "reason": "serialized_parts_shape_invalid"},
        )
    return tuple(cast(dict[str, JsonValue], dict(part)) for part in parts)


def _payload_content(payload: Mapping[str, JsonValue]) -> JsonValue:
    return payload.get("content")


def _tool_content(part: ToolReturnPart, payload: Mapping[str, JsonValue]) -> JsonValue:
    values = part.content if isinstance(part.content, list) else [part.content]
    raw = _payload_content(payload)
    serialized = raw if isinstance(raw, list) else [raw]
    result: list[JsonValue] = []
    for index, item in enumerate(values):
        if isinstance(item, (ReferencedContent, TextContent, BinaryContent, ImageUrl,
                             AudioUrl, DocumentUrl, VideoUrl, UploadedFile)):
            result.append(_user_content(UserPromptPart([item]), payload)[0])
        else:
            result.append(serialized[index])
    return result if isinstance(part.content, list) else result[0]


def _user_content(part: UserPromptPart, payload: Mapping[str, JsonValue]) -> JsonValue:
    if isinstance(part.content, str):
        return part.content
    values: list[JsonValue] = []
    for item in part.content:
        if isinstance(item, str):
            values.append(item)
        elif isinstance(item, ReferencedContent):
            values.append({"kind": "referenced-content", "ref": item.ref.to_payload(),
                           "source": {"kind": item.source.kind, "id": item.source.id,
                                      "revision": item.source.revision},
                           "mime_type": item.media_type,
                           **({"origin": item.origin.to_payload()} if item.origin is not None else {}),
                           **({"identifier": item.identifier} if item.identifier is not None else {}),
                           **({"representation": item.representation} if item.representation != "binary" else {}),
                           **({"source_parameters": dict(item.source_parameters)} if item.source_parameters else {})})
        elif isinstance(item, TextContent):
            values.append(item.content)
        elif isinstance(item, BinaryContent):
            values.append(_binary_content(item))
        elif isinstance(item, ImageUrl):
            values.append(_url_content(item))
        elif isinstance(item, (AudioUrl, DocumentUrl, FileUrl, VideoUrl)):
            values.append(_url_content(item))
        elif isinstance(item, UploadedFile):
            values.append(
                {
                    "kind": "uploaded-file",
                    "file_id": item.file_id,
                    "provider_name": item.provider_name,
                    "mime_type": item.media_type,
                    "vendor_metadata": normalize_json_value(
                        item.vendor_metadata or {}
                    ),
                }
            )
        elif isinstance(item, CachePoint):
            values.append({"kind": "cache-point", "ttl": item.ttl})
        else:
            values.append({"kind": _part_kind(item, payload)})
    return values


def _binary_content(item: BinaryContent) -> dict[str, JsonValue]:
    value: dict[str, JsonValue] = {
        "kind": "binary",
        "mime_type": item.media_type,
        "size": len(item.data),
        "digest": hashlib.sha256(item.data).hexdigest(),
    }
    if item.identifier is not None:
        value["identifier"] = item.identifier
    if item.vendor_metadata is not None:
        value["vendor_metadata"] = normalize_json_value(item.vendor_metadata)
    return value


def _url_content(item: object) -> dict[str, JsonValue]:
    value: dict[str, JsonValue] = {
        "kind": str(getattr(item, "kind", "url")),
        "url": str(getattr(item, "url")),
    }
    for attribute, name in (("media_type", "mime_type"), ("identifier", "identifier")):
        candidate = getattr(item, attribute, None)
        if candidate is not None:
            value[name] = str(candidate)
    metadata = getattr(item, "vendor_metadata", None)
    if metadata is not None:
        value["vendor_metadata"] = normalize_json_value(metadata)
    return value


def _part_kind(part: object, payload: Mapping[str, JsonValue]) -> str:
    for candidate in (
        getattr(part, "part_kind", None),
        getattr(part, "kind", None),
        payload.get("part_kind"),
        payload.get("kind"),
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return "unknown_part"


def _optional_string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = [
    "EXECUTION_TRANSCRIPT_VIEW_V1",
    "SESSION_HISTORY_VIEW_V1",
    "count_execution_transcript_items",
    "count_session_history_items",
    "project_execution_transcript_message",
    "project_session_history_message",
]
