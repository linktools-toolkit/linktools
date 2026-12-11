#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical persistence conversion and active model-context projection."""

import binascii
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import cast

from pydantic import TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError
from pydantic_ai import RequestUsage
from pydantic_ai.settings import ThinkingEffort
from typing import get_args
from pydantic_ai.messages import (
    BinaryContent, CompactionPart, FilePart, InstructionBaselinePart, InstructionDeltaPart, InstructionDigest,
    InstructionId, InstructionPart, SerializedInstructionId, ModelMessage, ModelMessagesTypeAdapter, ModelRequest,
    ModelRequestAttempt, ModelResponse, NativeToolReturnPart, RetryFeedbackCause, RetryFeedbackPart, RetryInfo,
    SpeechPart, SystemPromptPart, TextContent, TextPart, ToolCallPart, ToolRetryCause, ToolReturn, ToolReturnPart,
    UserContent, UserPromptPart,
)

try:
    from pydantic_ai.messages import ModelSettingsDeltaPart
except ImportError:
    ModelSettingsDeltaPart = None

from ..core import JsonValue, canonical_json_bytes, normalize_json_value
from ..errors import AIError, ErrorCode
from ._input import model_input_content as _model_input_content
from ._referenced_content import ReferencedContent, ReferencedInputOrigin, _ATTACHMENT_COMPANION
from ._response import project_model_attempts, project_model_response_attempts as _project_model_response_attempts
from ._attachment import binary_attachment_text, has_binary_attachment_metadata
from ._attachment_completion import attachment_completion_groups, seal_attachment_completion, split_attachment_completion
from ._user_content_codec import RetiredReferencedContent, decode_user_content_item, encode_user_content_item
from ._json_snapshot import stable_json_snapshot
from ._tool_return_codec import decode_tool_return_content, encode_tool_return_content

THINKING_ELAPSED_MS_METADATA_KEY = "linktools.ai.thinking_elapsed_ms"
MCP_CALL_SELECTORS_METADATA_KEY = "linktools.ai.mcp_call_selectors"
TOOL_ARGUMENT_PREVIEWS_METADATA_KEY = "linktools.ai.tool_argument_previews"
TOOL_ELAPSED_MS_METADATA_KEY = "linktools.ai.tool_elapsed_ms"
THINKING_STARTED_AT_METADATA_KEY = "linktools.ai.thinking_started_at"
TOOL_STARTED_AT_METADATA_KEY = "linktools.ai.tool_started_at"


def message_part_timing(message: ModelMessage, key: str) -> tuple[str | None, int | None]:
    """Read the observed start and duration, or only duration on an older message."""
    duration_key, start_key = (
        (TOOL_ELAPSED_MS_METADATA_KEY, TOOL_STARTED_AT_METADATA_KEY) if isinstance(message, ModelRequest)
        else (THINKING_ELAPSED_MS_METADATA_KEY, THINKING_STARTED_AT_METADATA_KEY)
    )
    metadata = message.metadata or {}
    starts = metadata.get(start_key)
    durations = metadata.get(duration_key)
    start = starts.get(key) if isinstance(starts, Mapping) else None
    duration = durations.get(key) if isinstance(durations, Mapping) else None
    return start if isinstance(start, str) else None, duration if type(duration) is int and duration >= 0 else None

OUTPUT_LIMIT_CORRECTION_METADATA_KEY = "linktools.ai.output_limit_correction"

TOOL_DELIVERY_METADATA_KEY = "linktools.ai.tool_delivery"


def delivery_counts(value: object, *, partial_only: bool = False) -> dict[str, JsonValue] | None:
    """Normalize explicitly confirmed coverage; partial means some but not all."""
    if not isinstance(value, Mapping):
        return None
    requested, delivered = value.get("requested"), value.get("delivered")
    if type(requested) is not int or type(delivered) is not int or not 0 <= delivered <= requested <= 9_007_199_254_740_991:
        return None
    if partial_only and (delivered == 0 or delivered == requested):
        return None
    return {"requested": requested, "delivered": delivered}


def tool_delivery_summary(part: object) -> str | None:
    """Project only producer-declared partial delivery counts from a successful tool return."""
    if not isinstance(part, ToolReturnPart) or part.outcome != "success" or not isinstance(part.metadata, Mapping):
        return None
    counts = delivery_counts(part.metadata.get(TOOL_DELIVERY_METADATA_KEY), partial_only=True)
    return None if counts is None else f'{counts["delivered"]}/{counts["requested"]}'


DELEGATE_CALL_METADATA_KEY = "linktools.ai.delegate_call"
DELEGATE_RESULT_METADATA_KEY = "linktools.ai.delegate_result"
PARTIAL_SUCCESS = "PARTIAL_SUCCESS"


def delegate_result_summary(value: object, *, tool_names: tuple[str, ...] = ("delegate_task",)) -> dict[str, JsonValue] | None:
    """Project only confirmed delivery counts and a public status code from a delegate receipt."""
    failed = False
    if isinstance(value, ToolReturnPart):
        if value.tool_name not in tool_names or value.outcome not in ("success", "failed"):
            return None
        failed = value.outcome == "failed"
        value = value.content
        if (not isinstance(value, Mapping)
                or value.get("status") != ("FAILED" if failed else "SUCCEEDED")
                or not isinstance(value.get("execution_id"), str) or not value["execution_id"]):
            return None
    elif isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, Mapping):
        return None
    result: dict[str, JsonValue] = {}
    if (delivery := delivery_counts(value.get("delivery"))) is not None:
        result["delivery"] = delivery
        if value.get("delivery_status") == PARTIAL_SUCCESS and delivery_counts(delivery, partial_only=True) is not None:
            result["delivery_status"] = PARTIAL_SUCCESS
    if failed and "delivery_status" not in result:
        return None
    if isinstance(status := value.get("business_status"), Mapping):
        code = status.get("code")
        if isinstance(code, str) and len(code) <= 96 and re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+", code):
            result["business_status"] = {"code": code}
    return result or None


CANONICAL_OUTPUT_TOOL_NAME = "linktools_final_output"
_PYDANTIC_OUTPUT_ACCEPTED = "Final result processed."


def canonical_structured_output_reference(messages: Sequence[ModelMessage]) -> tuple[int, int]:
    """Locate the dedicated output call in the last model response."""
    response_index = next((position for position in range(len(messages) - 1, -1, -1)
                           if isinstance(messages[position], ModelResponse)), -1)
    if response_index < 0:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "structured_output_reference", "reason": "model_response_missing"},
        )
    calls = [(position, part.tool_call_id) for position, part in enumerate(messages[response_index].parts)
             if isinstance(part, ToolCallPart) and part.tool_name == CANONICAL_OUTPUT_TOOL_NAME]
    if len(calls) == 1:
        return response_index, calls[0][0]
    if not calls:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "structured_output_reference", "reason": "structured_output_call_missing"},
        )

    # The SDK acknowledges the selected call and also writes successful-looking
    # receipts for skipped alternatives. Match its durable selection, not order.
    acknowledged = [
        part.tool_call_id
        for request in messages[response_index + 1:] if isinstance(request, ModelRequest)
        for part in request.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == CANONICAL_OUTPUT_TOOL_NAME
        and part.outcome == "success" and part.content == _PYDANTIC_OUTPUT_ACCEPTED
    ]
    if len(acknowledged) == 1:
        winners = [position for position, call_id in calls if call_id == acknowledged[0]]
        if len(winners) == 1:
            return response_index, winners[0]
    raise AIError(
        ErrorCode.STORAGE_INTEGRITY_ERROR,
        safe_details={"phase": "structured_output_reference", "reason": "structured_output_acknowledgement_ambiguous"},
    )


def canonical_structured_output(
    messages: Sequence[ModelMessage], ref: Sequence[int],
) -> dict[str, JsonValue]:
    """Restore validated JSON from its immutable SDK output occurrence, not business tool args."""
    if (not isinstance(ref, (tuple, list)) or len(ref) != 2
            or any(type(value) is not int or value < 0 for value in ref)
            or tuple(ref) != canonical_structured_output_reference(messages)):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "structured_output_decode", "reason": "structured_output_reference_invalid"},
        )
    index, part_index = ref
    part = messages[index].parts[part_index]
    acknowledged = sum(
        isinstance(returned, ToolReturnPart)
        and returned.tool_name == CANONICAL_OUTPUT_TOOL_NAME and returned.tool_call_id == part.tool_call_id
        for request in messages[index + 1:] if isinstance(request, ModelRequest)
        for returned in request.parts
    )
    if acknowledged != 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "structured_output_decode", "reason": "structured_output_acknowledgement_invalid"},
        )
    try:
        parsed = normalize_json_value(part.args_as_dict())
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "structured_output_decode", "reason": "structured_output_arguments_invalid"},
        ) from error
    if not isinstance(parsed, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "structured_output_decode", "reason": "structured_output_arguments_not_object"},
        )
    return parsed


_MESSAGE_VERSION = 1
_HOST_CONTENT = "linktools-content"
_SUMMARY_KIND = "runtime-summary-prompt"
_USAGE_ADAPTER = TypeAdapter(RequestUsage)
_USER_CONTENT_ADAPTER = TypeAdapter(UserContent)
_DURATION_ADAPTER = TypeAdapter(timedelta)
_INSTRUCTION_ID_ADAPTER = TypeAdapter(SerializedInstructionId)
_USAGE_TOKEN_FIELDS = tuple(field.name for field in fields(RequestUsage) if field.name.endswith("_tokens"))
_CORRELATED_PARTS = frozenset({
    "tool-call", "builtin-tool-call", "tool-return", "builtin-tool-return",
})


@dataclass
class SummaryPromptPart(SystemPromptPart):
    """Runtime-owned compaction provenance, serialized outside the SDK union."""


def session_compaction_summaries(messages: Sequence[ModelMessage]) -> tuple[SummaryPromptPart | CompactionPart, ...]:
    """Identify trusted Runtime and Harness summaries in the retained context."""
    return tuple(
        part for message in messages if isinstance(message, ModelRequest) for part in message.parts
        if isinstance(part, SummaryPromptPart)
        or (isinstance(part, CompactionPart) and isinstance(part.content, str)
            and (part.metadata or {}).get("pydantic-ai-harness.compaction.summary.v1") is True
            and part.provider_name is None and part.id is None and part.provider_details is None)
    )


def without_history_system_prompts(
    messages: Sequence[ModelMessage],
) -> list[ModelMessage]:
    """Project current context without replacing trusted summaries or source data."""
    values: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            parts = [
                part for part in message.parts
                if not isinstance(part, SystemPromptPart)
                or isinstance(part, SummaryPromptPart)
            ]
            if not parts:
                continue
            message = replace(message, parts=parts)
        values.append(message)
    return values


def project_provider_messages(
    messages: Sequence[ModelMessage],
) -> list[ModelMessage]:
    """Render Runtime summaries and remove attachment grouping from the provider view."""
    return [
        replace(message, parts=[
            _system_prompt(part) if isinstance(part, SummaryPromptPart)
            else _project_attachment_companions(part)
            if isinstance(part, (UserPromptPart, ToolReturnPart)) else part
            for part in message.parts
        ]) if isinstance(message, ModelRequest) else message
        for message in messages
    ]


def _companion_offset(item: object) -> int:
    if type(item) is TextContent and isinstance(item.metadata, Mapping):
        offset = item.metadata.get(_ATTACHMENT_COMPANION)
        if type(offset) is int and offset > 0:
            return offset
    return 0


def _project_attachment_companions(
    part: UserPromptPart | ToolReturnPart,
) -> UserPromptPart | ToolReturnPart:
    items = _model_input_content(part)
    if not any(_companion_offset(item) for item in items):
        return part
    content = [item.content if _companion_offset(item) else item for item in items]
    return replace(part, content=content if isinstance(part, UserPromptPart) or isinstance(part.content, list) else content[0])


def _portable_json(value: object) -> JsonValue:
    if value is None or isinstance(value, (bool, int, str)):
        return cast(JsonValue, value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("durable message JSON requires finite floats")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("durable message mappings require string keys")
        return {
            key: _portable_json(value[key])
            for key in sorted(value)
        }
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    ):
        return [_portable_json(item) for item in value]
    try:
        return stable_json_snapshot(value)
    except (TypeError, ValueError) as error:
        raise TypeError("durable message value is not JSON portable") from error


def project_transient_binary_content(
    messages: Sequence[ModelMessage], *, execution_id: str | None = None,
) -> tuple[ModelMessage, ...]:
    """Retire consumed media, honoring group retention only within its execution."""
    values = tuple(messages)
    seen_complete_response = False
    pending_groups: set[str] = set()
    completed_groups: set[str] = set()
    changed = False
    projected_reversed: list[ModelMessage] = []

    for message in reversed(values):
        if isinstance(message, ModelResponse):
            if message.state == "complete":
                seen_complete_response = True
            completed_groups.update(pending_groups)
            pending_groups.clear()
            projected_reversed.append(message)
            continue
        if not isinstance(message, ModelRequest):
            projected_reversed.append(message)
            continue

        message_changed = False
        parts = []
        for part in message.parts:
            if execution_id is not None and isinstance(part, ToolReturnPart) and part.metadata:
                pending_groups.update(attachment_completion_groups(part, execution_id))
            if not seen_complete_response or not isinstance(part, (UserPromptPart, ToolReturnPart)):
                parts.append(part)
                continue
            content = []
            part_changed = False
            items = _model_input_content(part)
            retained = set()
            for index, item in enumerate(items):
                offset = _companion_offset(item)
                if (0 < offset <= index
                        and index - offset not in retained
                        and isinstance(items[index - offset], (ReferencedContent, RetiredReferencedContent))
                        and (not isinstance(part, ToolReturnPart) or part.outcome == "success")):
                    part_changed = True
                    continue
                if isinstance(item, ReferencedContent):
                    if (execution_id is not None and item.retire_on == "group_completion"
                            and item.origin is not None and item.origin.execution_id == execution_id
                            and item.attachment_group not in completed_groups):
                        retained.add(index)
                        content.append(item)
                        continue
                    descriptor = encode_user_content_item(item)
                    canonical = decode_user_content_item(descriptor)
                    content.append(RetiredReferencedContent(canonical, canonical.retirement_summary or canonical.content))
                    part_changed = True
                elif isinstance(item, BinaryContent):
                    if not has_binary_attachment_metadata(item, message):
                        content.append(binary_attachment_text(item))
                    part_changed = True
                else:
                    content.append(item)
            if part_changed:
                if isinstance(part, ToolReturnPart):
                    # Empty results still acknowledge their original tool call.
                    value = content if isinstance(part.content, list) else (content[0] if content else "")
                    parts.append(replace(part, content=value))
                elif content:
                    parts.append(replace(part, content=content))
                message_changed = True
            else:
                parts.append(part)
        if message_changed:
            projected_reversed.append(replace(message, parts=parts))
            changed = True
        else:
            projected_reversed.append(message)

    if not changed:
        return values
    projected_reversed.reverse()
    return tuple(projected_reversed)


def bind_referenced_input_origin(result: object, origin: ReferencedInputOrigin) -> object:
    """Project an actual tool invocation onto direct referenced return positions.

    Existing origins stay with forwarded references. JSON snapshots and nested
    data are not interpreted as descriptors or assigned invented provenance.
    """
    def bind(value: object) -> object:
        if isinstance(value, ReferencedContent) and value.origin is None:
            return value.with_origin(origin)
        return value

    if isinstance(result, ToolReturn):
        value = result.return_value
        content = result.content
        return replace(result,
                       return_value=[bind(item) for item in value] if isinstance(value, list) else bind(value),
                       content=[bind(item) for item in content]
                       if isinstance(content, Sequence) and not isinstance(content, str) else content)
    return [bind(item) for item in result] if isinstance(result, list) else bind(result)


def binary_content_usage(messages: Sequence[ModelMessage]) -> tuple[int, int]:
    """Count pending input bytes in user prompts and native tool results."""
    count = 0
    total_bytes = 0
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            for item in _model_input_content(part):
                if isinstance(item, ReferencedContent):
                    count += 1
                    total_bytes += item.ref.size
                elif isinstance(item, BinaryContent):
                    count += 1
                    total_bytes += len(item.data)
    return count, total_bytes


def encode_model_messages(messages: Sequence[ModelMessage]) -> bytes:
    """Encode native message fields with the Runtime-owned durable extensions."""
    try:
        return canonical_json_bytes(_encode_messages(messages))
    except PydanticSerializationError:
        # Native diagnostics can embed message bodies; do not expose them as codec errors.
        raise ValueError("durable native message value is invalid") from None


def model_attempts_details(
    attempts: Sequence[object], *, content_omission_reason: str | None = None,
) -> JsonValue:
    """Reuse the durable attempt shape for terminal failure diagnostics."""
    return _encode_model_attempts(project_model_attempts(
        attempts, content_omission_reason=content_omission_reason,
    ))


def model_attempts_usage(attempts: Sequence[object] | None) -> RequestUsage | None:
    """Sum only usage the SDK reported; an entirely unmeasured set stays unknown.

    This subtotal is not another provider request and must not be repriced.
    Non-streaming SDK accounting already consumes it; only the streaming
    failure boundary bridges the SDK's otherwise unaccounted exception group.
    """
    result = None
    for value in attempts or ():
        attempt = _model_request_attempt(value)
        if attempt.usage is not None:
            if result is None:
                result = RequestUsage()
            result.incr(attempt.usage)
    return result


def model_response_usage(response: ModelResponse) -> RequestUsage:
    """Project known billed usage without mutating or recounting SDK run usage."""
    result = RequestUsage()
    result.incr(response.usage)
    attempts = model_attempts_usage(response.failed_attempts)
    if attempts is not None:
        result.incr(attempts)
    return result


def _model_request_attempt(attempt: object) -> ModelRequestAttempt:
    if not isinstance(attempt, ModelRequestAttempt):
        raise TypeError("model request attempt is invalid")
    return attempt


def freeze_model_messages(
    messages: Sequence[ModelMessage],
) -> tuple[ModelMessage, ...]:
    """Freeze model messages through the canonical persistence codec."""
    return decode_frozen_model_messages(encode_model_messages(messages))


def _parse_model_message_payload(raw: bytes, *, require_canonical: bool = True) -> list[JsonValue]:
    try:
        value = json.loads(raw.decode("utf-8"))
        if require_canonical and canonical_json_bytes(cast(JsonValue, value)) != raw:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "model_message_decode", "reason": "model_message_json_noncanonical"},
            )
    except AIError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_decode", "reason": "model_message_json_invalid"},
        ) from error
    if not isinstance(value, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_decode", "reason": "model_message_payload_not_array"},
        )
    return cast(list[JsonValue], value)


def _read_model_message_payloads(
    payloads: Iterable[bytes], *, decode: bool,
) -> tuple[bytes, tuple[ModelMessage, ...]]:
    fragments: list[bytes | memoryview] = [b"["]
    messages: list[ModelMessage] = []
    try:
        for raw in payloads:
            leaf = _parse_model_message_payload(raw)
            if len(leaf) != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "model_message_batch_decode", "reason": "model_message_leaf_cardinality"},
                )
            if len(fragments) > 1:
                fragments.append(b",")
            fragments.append(memoryview(raw)[1:-1])
            if decode:
                messages.append(_decode_message(leaf[0]))
    except AIError:
        raise
    except ValidationError:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_batch_decode", "reason": "model_message_schema_invalid"},
        ) from None
    except (TypeError, ValueError, KeyError, binascii.Error) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_batch_decode", "reason": "model_message_content_invalid"},
        ) from error
    fragments.append(b"]")
    return b"".join(fragments), tuple(messages)


def combine_model_message_payloads(payloads: Iterable[bytes]) -> bytes:
    """Combine validated singleton arrays without materializing SDK defaults.

    Message semantics are checked by the normal decoder when consumed. Original
    canonical fragments are framed once, without copying each array's contents.
    """
    return _read_model_message_payloads(payloads, decode=False)[0]


def decode_model_message_payloads(
    payloads: Iterable[bytes],
) -> tuple[bytes, tuple[ModelMessage, ...]]:
    """Read singleton message arrays and retain their original canonical bytes."""
    return _read_model_message_payloads(payloads, decode=True)


def decode_model_messages(raw: bytes) -> tuple[ModelMessage, ...]:
    return _decode_model_message_values(_parse_model_message_payload(raw))


def decode_frozen_model_messages(raw: bytes) -> tuple[ModelMessage, ...]:
    """Decode owned bytes already written or validated by the canonical codec."""
    return _decode_model_message_values(_parse_model_message_payload(raw, require_canonical=False))


def _decode_model_message_values(values: list[JsonValue]) -> tuple[ModelMessage, ...]:
    try:
        return tuple(_decode_message(item) for item in values)
    except AIError:
        raise
    except ValidationError:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_decode", "reason": "model_message_schema_invalid"},
        ) from None
    except (TypeError, ValueError, KeyError, binascii.Error) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_decode", "reason": "model_message_content_invalid"},
        ) from error


def native_checkpoint_messages(messages: Sequence[ModelMessage], *, restore: bool = False) -> list[ModelMessage]:
    """Carry host input descriptors through native TextContent metadata."""
    return list(iter_native_checkpoint_messages(messages, restore=restore))


def iter_native_checkpoint_messages(
    messages: Iterable[ModelMessage], *, restore: bool = False,
) -> Iterator[ModelMessage]:
    """Carry host input descriptors through native TextContent metadata.

    Only explicit supported input positions are adapted. Opaque application JSON
    is never recursively inspected, and referenced bodies remain with the authorized loader.
    Colliding ordinary values use an envelope in the legacy reader's rejected space.
    """
    def content(value: object) -> object:
        if not restore and isinstance(value, (ReferencedContent, RetiredReferencedContent)):
            return TextContent(value.content, metadata={_HOST_CONTENT: {
                "type": "runtime-reference", "value": encode_user_content_item(value),
            }})
        # ToolReturnPart.content is SDK Any: a native TextContent serializes back
        # to this plain object. Interpret only the exact tagged input envelope.
        metadata = value.metadata if isinstance(value, TextContent) else (
            value["metadata"] if isinstance(value, Mapping)
            and set(value) == {"kind", "content", "metadata"}
            and value["kind"] == "text-content" else None
        )
        if (isinstance(metadata, Mapping) and set(metadata) == {_HOST_CONTENT}
                and isinstance(metadata[_HOST_CONTENT], Mapping)
                and metadata[_HOST_CONTENT].get("type") == "runtime-reference"):
            try:
                marker = metadata[_HOST_CONTENT]
                if not restore:
                    native = isinstance(value, TextContent)
                    payload = {"kind": "native" if native else "json", "value": (
                        _dump_native(_USER_CONTENT_ADAPTER, value) if native else _portable_json(value)
                    )}
                    return TextContent(value.content if native else "", metadata={_HOST_CONTENT: {
                        "type": "runtime-reference", "version": 2, "value": payload,
                    }})
                if "version" in marker:
                    if (set(marker) != {"type", "version", "value"}
                            or type(marker["version"]) is not int or marker["version"] != 2):
                        raise ValueError("invalid native content envelope version")
                    payload = marker["value"]
                    if not isinstance(payload, Mapping) or set(payload) != {"kind", "value"}:
                        raise ValueError("invalid native content envelope")
                    if payload["kind"] == "native":
                        return _USER_CONTENT_ADAPTER.validate_python(payload["value"])
                    if payload["kind"] == "json":
                        return _portable_json(payload["value"])
                    raise ValueError("invalid native content envelope kind")
                if set(marker) != {"type", "value"}:
                    raise ValueError("invalid native reference marker")
                decoded = decode_user_content_item(marker["value"])
                if not isinstance(decoded, (ReferencedContent, RetiredReferencedContent)):
                    raise ValueError("native host input is not a reference descriptor")
                return decoded
            except (TypeError, ValueError, KeyError) as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "model_message_restore", "reason": "native_input_reference_invalid"},
                ) from error
        return value

    for message in messages:
        if not isinstance(message, ModelRequest):
            yield message
            continue
        parts = []
        changed = False
        for part in message.parts:
            items = _model_input_content(part)
            projected = tuple(content(item) for item in items)
            if any(left is not right for left, right in zip(items, projected, strict=True)):
                value = (list(projected) if isinstance(part, UserPromptPart) or isinstance(part.content, list)
                         else projected[0])
                try:
                    part = replace(part, content=value)
                except (TypeError, ValueError) as error:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "model_message_restore", "reason": "native_input_content_invalid"},
                    ) from error
                changed = True
            parts.append(part)
        yield replace(message, parts=parts) if changed else message


def _system_prompt(part: SystemPromptPart) -> SystemPromptPart:
    return SystemPromptPart(**{
        field.name: getattr(part, field.name) for field in fields(SystemPromptPart) if field.init
    })


def _normalize_native_wire(source: object, wire: object) -> object:
    """Check pre-JSON values and order open metadata sets in one linear pass."""
    if isinstance(source, float) and not math.isfinite(source):
        raise ValueError("durable message JSON requires finite floats")
    if isinstance(source, Mapping):
        for key, item in source.items():
            if not isinstance(key, str):
                raise TypeError("durable message mappings require string keys")
            if isinstance(wire, dict) and key in wire:
                wire[key] = _normalize_native_wire(item, wire[key])
            else:
                _normalize_native_wire(item, None)
    elif isinstance(source, (list, tuple)):
        for index, item in enumerate(source):
            if isinstance(wire, list) and index < len(wire):
                wire[index] = _normalize_native_wire(item, wire[index])
            else:
                _normalize_native_wire(item, None)
    elif isinstance(source, (set, frozenset)):
        return stable_json_snapshot(source)
    return wire


def _dump_native(adapter: TypeAdapter, value: object) -> object:
    # Keep the pre-JSON snapshot: native JSON serialization can erase NaN or key types.
    source = adapter.dump_python(value, mode="python", warnings="error")
    wire = adapter.dump_python(value, mode="json", warnings="error")
    return _normalize_native_wire(source, wire)


def _recorded_settings(value: object) -> dict[str, JsonValue]:
    # Recorded windows are open JSON, unlike the SDK's model settings TypedDict.
    result = _portable_json(value)
    if not isinstance(result, dict):
        raise ValueError("recorded model settings must be an object")
    thinking = result.get("thinking")
    if thinking is not None and thinking not in get_args(ThinkingEffort):
        raise ValueError("recorded thinking setting is invalid")
    return result


def _tool_return_with_content(
    part: ToolReturnPart | NativeToolReturnPart, content: object, tool_kind: str | None,
) -> ToolReturnPart | NativeToolReturnPart:
    if tool_kind is not None and not isinstance(tool_kind, str):
        raise TypeError("tool kind must be a string")
    owner = NativeToolReturnPart if isinstance(part, NativeToolReturnPart) else ToolReturnPart
    restored = owner(**{
        field.name: (content if field.name == "content" else tool_kind if field.name == "tool_kind"
                     else getattr(part, field.name))
        for field in fields(owner) if field.init
    })
    restored = owner.narrow_type(restored)
    if restored.tool_kind != tool_kind:
        raise ValueError("tool content does not substantiate its native kind")
    return restored


def _validate_message_facts(message: ModelMessage) -> None:
    """Enforce durable invariants absent from the SDK's authoring dataclasses."""
    usages = []
    if isinstance(message, ModelResponse):
        usages.append(message.usage)
        for attempt in message.failed_attempts or ():
            if not isinstance(attempt.duration, timedelta) or attempt.duration < timedelta():
                raise ValueError("model request attempt duration is invalid")
            if not isinstance(attempt.timestamp, datetime) or attempt.timestamp.tzinfo is None:
                raise ValueError("model request attempt timestamp must include a timezone")
            if attempt.usage is not None:
                usages.append(attempt.usage)
    for usage in usages:
        if usage.cost is not None and (not isinstance(usage.cost, Decimal) or not usage.cost.is_finite()):
            raise ValueError("usage cost is invalid")
        for name in _USAGE_TOKEN_FIELDS:
            count = getattr(usage, name)
            if type(count) is not int or count < 0:
                raise ValueError("usage token count must be a nonnegative integer")
    for part in message.parts:
        content = (part.content if isinstance(part, UserPromptPart) else
                   [part.content] if isinstance(part, FilePart) else
                   [part.audio] if isinstance(part, SpeechPart) else ())
        if not isinstance(content, str):
            for item in content:
                if isinstance(item, BinaryContent) and (not isinstance(item.media_type, str) or not item.media_type):
                    raise ValueError("binary content media type is invalid")
        if isinstance(part, SpeechPart) and part.interrupted_at_ms is not None:
            if type(part.interrupted_at_ms) is not int or part.interrupted_at_ms < 0:
                raise ValueError("speech interruption position is invalid")
        retry = getattr(part, "retry", None)
        if retry is not None:
            if not isinstance(retry, RetryInfo):
                raise TypeError("retry information is invalid")
            cause_type = (RetryFeedbackCause
                          if isinstance(part, RetryFeedbackPart)
                          else ToolRetryCause)
            if retry.cause not in get_args(cause_type):
                raise ValueError("retry cause is invalid")
            for budget in (retry.attempt, retry.max_retries):
                if budget is not None and type(budget) is not int:
                    raise ValueError("retry budget must be an integer or null")
        instructions = (part.instructions if isinstance(part, InstructionBaselinePart)
                        else [part] if isinstance(part, InstructionDeltaPart) else ())
        for instruction in instructions:
            if not isinstance(instruction, (InstructionPart, InstructionDigest, InstructionDeltaPart)):
                raise TypeError("instruction value is invalid")
            if instruction.id is not None and not isinstance(instruction.id, InstructionId):
                raise TypeError("instruction identity is invalid")
            if instruction.id is not None:
                identity = _INSTRUCTION_ID_ADAPTER.validate_python(str(instruction.id))
                if identity is None:
                    raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
                if identity != instruction.id:
                    raise ValueError("instruction identity is not durably representable")
            digest = (instruction.content_hash if isinstance(instruction, InstructionDigest)
                      else instruction.base_hash if isinstance(instruction, InstructionDeltaPart) else None)
            if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                                       or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("instruction digest is invalid")


def _encode_messages(messages: Sequence[ModelMessage]) -> list[JsonValue]:
    lowered = []
    patches = []
    for mi, message in enumerate(messages):
        _validate_message_facts(message)
        if isinstance(message, ModelResponse):
            message = _project_model_response_attempts(message)
        parts = []
        for pi, part in enumerate(message.parts):
            if ModelSettingsDeltaPart is not None and isinstance(part, ModelSettingsDeltaPart):
                settings = _recorded_settings(part.settings)
                parts.append(replace(part, settings={}))
                patches.append((mi, pi, "settings", settings))
            elif isinstance(part, SummaryPromptPart):
                parts.append(_system_prompt(part))
                patches.append((mi, pi, "summary", None))
            elif isinstance(part, UserPromptPart) and not isinstance(part.content, str):
                content = []
                for ci, item in enumerate(part.content):
                    if isinstance(item, (ReferencedContent, RetiredReferencedContent)):
                        content.append(TextContent(""))
                        patches.append((mi, pi, ci, {
                            "kind": _HOST_CONTENT, "value": encode_user_content_item(item),
                        }))
                    else:
                        content.append(item)
                parts.append(replace(part, content=content))
            elif isinstance(part, (ToolReturnPart, NativeToolReturnPart)):
                patches.append((mi, pi, "tool", (encode_tool_return_content(part.content), part.tool_kind, part)))
                # The content owner preserves host references and snapshots. Native kind
                # promotion happens against restored content, never its JSON placeholder.
                parts.append(_tool_return_with_content(part, "", None))
            else:
                parts.append(part)
        lowered.append(replace(message, parts=parts))
    wire = _dump_native(ModelMessagesTypeAdapter, lowered)
    for mi, pi, target, value in patches:
        part = wire[mi]["parts"][pi]
        if target == "summary":
            part["part_kind"] = _SUMMARY_KIND
        elif target == "settings":
            part["settings"] = value
        elif target == "tool":
            content, tool_kind, original = value
            _tool_return_with_content(original, original.content, tool_kind)
            part["content"], part["tool_kind"] = content, tool_kind
        else:
            part["content"][target] = value
    for message, original in zip(wire, lowered):
        message["version"] = _MESSAGE_VERSION
        if isinstance(original, ModelResponse):
            # The nested native attempt schema omits provider usage extensions.
            # Delegate this value to its own native adapter, not another field map.
            for index, attempt in enumerate(original.failed_attempts or ()):
                if attempt.usage is not None:
                    message["failed_attempts"][index]["usage"] = _dump_native(_USAGE_ADAPTER, attempt.usage)
    return wire


def _legacy_message_wire(value: dict[str, object]) -> dict[str, object]:
    """Lower the frozen filesystem message format without altering its stored bytes."""
    if "conversation_id" in value:
        raise ValueError("message contains conflicting conversation identities")
    wire = dict(value)
    wire["conversation_id"] = wire.pop("agent_conversation_id")

    def content(raw: object) -> object:
        item = decode_user_content_item(raw)
        if isinstance(item, (ReferencedContent, RetiredReferencedContent)):
            return {"kind": _HOST_CONTENT, "value": raw}
        return _dump_native(_USER_CONTENT_ADAPTER, item)

    def usage(raw: object) -> object:
        if not isinstance(raw, dict):
            raise ValueError("legacy usage must be an object")
        result = dict(raw)
        extensions = result.pop("extensions")
        if not isinstance(extensions, dict) or extensions.keys() & (result.keys() | {"extensions"}):
            raise ValueError("legacy usage extensions conflict with recorded fields")
        result.update(extensions)
        return result

    parts = []
    for original in wire["parts"]:
        if not isinstance(original, dict):
            raise ValueError("legacy message part must be an object")
        part = dict(original)
        kind = part.get("part_kind")
        if kind == "user-prompt":
            raw = part["content"]
            if not isinstance(raw, dict):
                raise ValueError("legacy prompt envelope is invalid")
            if raw.get("type") == "text" and set(raw) == {"type", "value"}:
                if not isinstance(raw["value"], str):
                    raise ValueError("legacy prompt text is invalid")
                part["content"] = raw["value"]
            elif raw.get("type") == "items" and set(raw) == {"type", "items"} and isinstance(raw["items"], list):
                part["content"] = [content(item) for item in raw["items"]]
            else:
                raise ValueError("legacy prompt envelope is invalid")
        elif kind == "file":
            part["content"] = content(part["content"])
        elif kind == "speech" and part.get("audio") is not None:
            part["audio"] = content(part["audio"])
        parts.append(part)
    wire["parts"] = parts
    if wire.get("kind") == "response":
        wire["usage"] = usage(wire["usage"])
        if wire.get("failed_attempts") is not None:
            if not isinstance(wire["failed_attempts"], list):
                raise ValueError("legacy attempts must be a list")
            attempts = []
            for original in wire["failed_attempts"]:
                if not isinstance(original, dict):
                    raise ValueError("legacy attempt must be an object")
                attempt = dict(original)
                duration = attempt.pop("duration_us")
                if type(duration) is not int or duration < 0 or "duration" in attempt:
                    raise ValueError("legacy attempt duration is invalid")
                try:
                    elapsed = timedelta(microseconds=duration)
                except OverflowError as error:
                    raise ValueError("legacy attempt duration is invalid") from error
                attempt["duration"] = _dump_native(_DURATION_ADAPTER, elapsed)
                if attempt.get("usage") is not None:
                    attempt["usage"] = usage(attempt["usage"])
                attempts.append(attempt)
            wire["failed_attempts"] = attempts
    return wire


def _validate_wire_usage_counts(usage: object) -> None:
    if isinstance(usage, dict) and any(
        key in usage and type(usage[key]) is not int for key in _USAGE_TOKEN_FIELDS
    ):
        raise ValueError("usage token count must be an integer")


def _decode_message(value: object) -> ModelMessage:
    if not isinstance(value, dict):
        raise ValueError("message must be an object")
    version = value.get("version")
    if type(version) is not int:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "model_message_decode", "reason": "model_message_version_invalid"},
        )
    if version != _MESSAGE_VERSION:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    if "kind" not in value or "parts" not in value or not isinstance(value["parts"], list):
        raise ValueError("durable message discriminators are required")
    if "agent_conversation_id" in value:
        value = _legacy_message_wire(value)
    wire = {key: item for key, item in value.items() if key != "version"}
    wire["parts"] = [dict(part) if isinstance(part, dict) else part for part in wire["parts"]]
    patches = []
    attempt_usages = []
    _validate_wire_usage_counts(wire.get("usage"))
    if isinstance(wire.get("failed_attempts"), list):
        wire["failed_attempts"] = [dict(attempt) if isinstance(attempt, dict) else attempt
                                   for attempt in wire["failed_attempts"]]
        for index, attempt in enumerate(wire["failed_attempts"]):
            if not isinstance(attempt, dict):
                continue
            if not isinstance(attempt.get("duration"), str):
                raise ValueError("model request attempt duration must be an ISO duration string")
            if attempt.get("usage") is not None:
                _validate_wire_usage_counts(attempt["usage"])
                usage = _USAGE_ADAPTER.validate_python(attempt["usage"])
                attempt_usages.append((index, usage))
                attempt["usage"] = None
    for pi, part in enumerate(wire["parts"]):
        if not isinstance(part, dict) or "part_kind" not in part:
            raise ValueError("durable part discriminator is required")
        kind = part["part_kind"]
        if "retry" in part and kind == "builtin-tool-return":
            raise ValueError("native tool returns cannot carry retry information")
        retry = part.get("retry")
        if isinstance(retry, dict) and any(
            retry.get(key) is not None and type(retry[key]) is not int for key in ("attempt", "max_retries")
        ):
            raise ValueError("retry budget must be an integer or null")
        content = (part.get("content") if kind == "user-prompt" else
                   [part.get("content")] if kind == "file" else
                   [part.get("audio")] if kind == "speech" else ())
        if isinstance(content, (list, tuple)):
            for item in content:
                if isinstance(item, dict) and "kind" not in item:
                    raise ValueError("durable content discriminator is required")
        instructions = (part.get("instructions", ()) if kind == "instruction-baseline"
                        else [part] if kind == "instruction-delta" else ())
        if isinstance(instructions, list):
            for instruction in instructions:
                if not isinstance(instruction, dict):
                    continue
                if instruction.get("part_kind") not in {"instruction", "instruction-digest", "instruction-delta"}:
                    raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
                if "dynamic" in instruction and type(instruction["dynamic"]) is not bool:
                    raise ValueError("instruction dynamic flag must be a boolean")
                identity = instruction.get("id")
                if isinstance(identity, str) and _INSTRUCTION_ID_ADAPTER.validate_python(identity) is None:
                    raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        if kind in _CORRELATED_PARTS and "tool_call_id" not in part:
            raise ValueError("durable tool correlation is required")
        if kind == "model-settings-delta":
            if "top_level" in part and type(part["top_level"]) is not bool:
                raise ValueError("recorded model settings window flag must be a boolean")
            patches.append((pi, "settings", _recorded_settings(part["settings"])))
            part["settings"] = {}
        elif kind == _SUMMARY_KIND:
            part["part_kind"] = "system-prompt"
            patches.append((pi, "summary", None))
        elif kind == "user-prompt" and isinstance(part.get("content"), list):
            part["content"] = list(part["content"])
            for ci, item in enumerate(part["content"]):
                if isinstance(item, dict) and item.get("kind") == _HOST_CONTENT:
                    if set(item) != {"kind", "value"}:
                        raise ValueError("host content envelope is invalid")
                    restored = decode_user_content_item(item["value"])
                    if not isinstance(restored, (ReferencedContent, RetiredReferencedContent)):
                        raise ValueError("host content must be a reference descriptor")
                    patches.append((pi, ci, restored))
                    part["content"][ci] = {"kind": "text-content", "content": ""}
        elif kind in {"tool-return", "builtin-tool-return"}:
            content = decode_tool_return_content(part["content"])
            patches.append((pi, "tool", (content, part.get("tool_kind"))))
            part["content"] = ""
            part["tool_kind"] = None
    try:
        message, = ModelMessagesTypeAdapter.validate_python([wire])
    except ValidationError as error:
        code = (ErrorCode.STORAGE_VERSION_UNSUPPORTED
                if all(item["type"] == "union_tag_invalid" for item in error.errors(include_input=False, include_context=False))
                else ErrorCode.STORAGE_INTEGRITY_ERROR)
        raise AIError(
            code,
            safe_details={"phase": "model_message_decode", "reason": (
                "model_message_part_type_unsupported" if code is ErrorCode.STORAGE_VERSION_UNSUPPORTED
                else "model_message_parts_invalid"
            )},
        ) from None
    for supplied, part in zip(wire["parts"], message.parts):
        visibility = supplied.get("ui_visibility")
        if visibility is not None and getattr(part, "ui_visibility", None) != visibility:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    for pi, target, restored in patches:
        part = message.parts[pi]
        if target == "summary":
            message.parts[pi] = SummaryPromptPart(**{
                field.name: getattr(part, field.name) for field in fields(SystemPromptPart) if field.init
            })
        elif target == "settings":
            part.settings = restored
        elif target == "tool":
            message.parts[pi] = _tool_return_with_content(part, *restored)
        else:
            part.content[target] = restored
    for index, usage in attempt_usages:
        message.failed_attempts[index] = replace(message.failed_attempts[index], usage=usage)
    _validate_message_facts(message)
    return message


def _encode_model_attempts(attempts: Sequence[object]) -> JsonValue:
    values: list[JsonValue] = []
    for value in attempts:
        attempt = _model_request_attempt(value)
        duration = attempt.duration
        if not isinstance(duration, timedelta) or duration < timedelta():
            raise ValueError("model request attempt duration is invalid")
        if not isinstance(attempt.timestamp, datetime) or attempt.timestamp.tzinfo is None:
            raise ValueError("model request attempt timestamp must include a timezone")
        if attempt.outcome not in {"error", "rejected"}:
            raise ValueError("model request attempt outcome is invalid")
        details: dict[str, JsonValue] = {
            "model_name": attempt.model_name,
            "provider_name": attempt.provider_name,
            "outcome": attempt.outcome,
            "error": attempt.error,
            "timestamp": _encode_datetime(attempt.timestamp),
            "duration_us": ((duration.days * 86400 + duration.seconds) * 1000000
                            + duration.microseconds),
            "usage": None if attempt.usage is None else _encode_usage(attempt.usage),
        }
        # These facts are not available on every supported SDK.
        if (kind := getattr(attempt, "kind", None)) is not None:
            details["kind"] = kind
        if (retry_after := getattr(attempt, "retry_after", None)) is not None:
            details["retry_after"] = retry_after
        values.append(details)
    return values


def _encode_usage(usage: RequestUsage) -> dict[str, JsonValue]:
    known = {
        "input_tokens": usage.input_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "output_tokens": usage.output_tokens,
        "input_audio_tokens": usage.input_audio_tokens,
        "cache_audio_read_tokens": usage.cache_audio_read_tokens,
        "output_audio_tokens": usage.output_audio_tokens,
        "details": _portable_json(usage.details),
        "cost": None if usage.cost is None else str(usage.cost),
    }
    extensions = {
        key: _portable_json(value)
        for key, value in sorted(usage.__dict__.items())
        if key not in known
    }
    known["extensions"] = extensions
    return cast(dict[str, JsonValue], known)


def _encode_datetime(value: datetime | None) -> JsonValue:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError("message timestamp must be datetime")
    encoded = value.isoformat()
    return encoded[:-6] + "Z" if encoded.endswith("+00:00") else encoded





def tool_error_message(part: ToolReturnPart) -> str | None:
    """Project model-visible tool feedback, without echoing structured validation inputs."""
    if part.outcome in {"failed", "denied", "retried"} and isinstance(part.content, str) and part.content:
        return part.content
    retry = getattr(part, "retry", None)
    if part.outcome == "retried" and retry is not None and retry.cause == "validation_error" and isinstance(part.content, list):
        lines = []
        for error in part.content[:5]:
            if not isinstance(error, Mapping) or not isinstance(message := error.get("msg"), str) or not message:
                continue
            loc = error.get("loc")
            field = ".".join(str(item) for item in loc if isinstance(item, (str, int))) if isinstance(loc, (list, tuple)) else ""
            lines.append(f"{field}: {message}" if field else message)
        return "\n".join(lines)[:2048] or None
    return None


def restore_turn_context(
    prompt: str | Sequence[UserContent], messages: Sequence[ModelMessage], *, interrupted: bool,
) -> tuple[ModelMessage, ...]:
    if interrupted:
        # Keep an explicit historical boundary: the SDK can merge adjacent
        # requests when reloading an already completed exchange.
        content = prompt if isinstance(prompt, str) else list(prompt)
        timestamp = datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (
            ModelRequest(parts=[UserPromptPart(content, timestamp=timestamp)]),
            ModelResponse(parts=[TextPart("[Runtime: This turn was interrupted before a final answer.]")],
                          timestamp=timestamp),
        )
    if not messages:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR, "Regenerable turn messages are missing",
            safe_details={"phase": "native_user_prompt_restore", "reason": "retained_messages_missing"},
        )
    restored = prompt if isinstance(prompt, str) else list(prompt)
    return (substitute_turn_input(messages[0], "", restored), *messages[1:])


def substitute_turn_input(
    message: ModelMessage, expected: str | Sequence[UserContent], value: str | Sequence[UserContent],
) -> ModelRequest:
    if not isinstance(message, ModelRequest):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR, "Regenerable turn has no matching admitted input",
            safe_details={"phase": "native_user_prompt_restore", "reason": "admitted_input_mismatch"},
        )
    prompts = [part for part in message.parts if isinstance(part, UserPromptPart)]
    if len(prompts) != 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR, "Regenerable turn has no matching admitted input",
            safe_details={"phase": "native_user_prompt_restore", "reason": "admitted_input_mismatch"},
        )
    [prompt] = prompts
    content = prompt.content
    same_input = (
        content == expected
        if isinstance(content, str) or isinstance(expected, str)
        else tuple(content) == tuple(expected)
    )
    if not same_input:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR, "Regenerable turn has no matching admitted input",
            safe_details={"phase": "native_user_prompt_restore", "reason": "admitted_input_mismatch"},
        )
    return replace(message, parts=[
        replace(part, content=value) if part is prompt else part for part in message.parts
    ])


# Tool-result protocol used by Runtime; not part of the model input facade.
__all__ = ['seal_attachment_completion', 'split_attachment_completion', 'OUTPUT_LIMIT_CORRECTION_METADATA_KEY', 'restore_turn_context', 'substitute_turn_input', 'CANONICAL_OUTPUT_TOOL_NAME', 'TOOL_DELIVERY_METADATA_KEY', 'delivery_counts', 'tool_delivery_summary', 'DELEGATE_CALL_METADATA_KEY', 'DELEGATE_RESULT_METADATA_KEY', 'PARTIAL_SUCCESS', 'delegate_result_summary', 'canonical_structured_output', 'canonical_structured_output_reference', 'THINKING_ELAPSED_MS_METADATA_KEY', 'THINKING_STARTED_AT_METADATA_KEY', 'TOOL_ARGUMENT_PREVIEWS_METADATA_KEY', 'MCP_CALL_SELECTORS_METADATA_KEY', 'TOOL_ELAPSED_MS_METADATA_KEY', 'TOOL_STARTED_AT_METADATA_KEY', 'message_part_timing', 'bind_referenced_input_origin', 'RetiredReferencedContent', 'SummaryPromptPart', 'session_compaction_summaries', 'UnsupportedUserContentKind', 'binary_attachment_text', 'binary_content_usage', 'bind_tool_return_attachments', 'combine_model_message_payloads', 'decode_model_message_payloads', 'decode_model_messages', 'decode_frozen_model_messages', 'decode_tool_return_content', 'decode_user_content_item', 'encode_model_messages', 'encode_tool_return_content', 'encode_user_content_item', 'file_tool_result_metadata', 'freeze_model_messages', 'has_binary_attachment_metadata', 'input_attachment_views', 'is_binary_attachment_text', 'model_attempts_details', 'model_attempts_usage', 'iter_native_checkpoint_messages', 'native_checkpoint_messages', 'model_response_usage', 'project_user_content_identity', 'project_provider_messages', 'project_transient_binary_content', 'rehydrate_deferred_tool_results', 'request_attachment_facts', 'stable_json_snapshot', 'tool_error_message', 'tool_return_content_digest', 'tool_return_content_matches', 'without_history_system_prompts']

from ._attachment import (binary_attachment_text, bind_tool_return_attachments, file_tool_result_metadata, has_binary_attachment_metadata, input_attachment_views, is_binary_attachment_text, request_attachment_facts)

from ._user_content_codec import (RetiredReferencedContent, UnsupportedUserContentKind, decode_user_content_item, encode_user_content_item, project_user_content_identity)

from ._json_snapshot import (stable_json_snapshot)

from ._tool_return_codec import (decode_tool_return_content, encode_tool_return_content, rehydrate_deferred_tool_results, tool_return_content_digest, tool_return_content_matches)
