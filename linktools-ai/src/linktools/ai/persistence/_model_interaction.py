#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small in-process contracts for model interaction observation."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime
from typing import cast

from pydantic import TypeAdapter
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from ..core import (
    JsonValue,
    UsageMetrics,
    canonical_json_bytes,
    normalize_json_value,
)
from ..errors import AIError, ErrorCode
from ..model import ModelClientRequest
from ..storage import StoredPayload
from ..model.messages import encode_model_messages
from ..model.messages import stable_json_snapshot
from .contracts import (
    ContextProjection,
    InlineContextBlock,
    ModelInteractionRecord,
    RuntimePayloadRef,
    StreamAttemptRecord,
    TranscriptMessageRef,
    TranscriptSpanRef,
)
from ._plan import PersistenceDomain

_ENVELOPE_VERSION = 1


@dataclass(frozen=True, slots=True)
class StagedContextSpan:
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("staged context span is invalid")


@dataclass(frozen=True, slots=True)
class StagedContextInline:
    payload_digest: str
    size: int

    def __post_init__(self) -> None:
        if (
            len(self.payload_digest) != 64
            or any(value not in "0123456789abcdef" for value in self.payload_digest)
            or self.size < 0
        ):
            raise ValueError("staged context inline is invalid")


StagedContextItem = StagedContextSpan | StagedContextInline | TranscriptSpanRef
StagedContextSource = TranscriptMessageRef | int | None


@dataclass(frozen=True, slots=True)
class StagedContextProjection:
    items: tuple[StagedContextItem, ...]

    def __post_init__(self) -> None:
        if any(
            not isinstance(
                item,
                (StagedContextSpan, StagedContextInline, TranscriptSpanRef),
            )
            for item in self.items
        ):
            raise ValueError("staged context projection is invalid")


@dataclass(frozen=True, slots=True)
class StagedStreamAttemptRecord:
    """One completed stream attempt; only failed partials own response content."""

    stream_attempt_seq: int
    status: str
    started_at: datetime
    finished_at: datetime
    duration_ns: int
    client_request_start: int
    client_request_end: int
    response_context: StagedContextProjection | None
    usage: UsageMetrics | None
    error_code: str | None
    error_type: str | None
    retry_scheduled: bool

    def __post_init__(self) -> None:
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in (
                self.stream_attempt_seq, self.duration_ns,
                self.client_request_start, self.client_request_end,
            ))
            or self.stream_attempt_seq < 1 or self.duration_ns < 0
            or self.client_request_start < 0 or self.client_request_end < self.client_request_start
            or self.status not in {"SUCCEEDED", "FAILED", "CANCELLED"}
            or not isinstance(self.started_at, datetime) or self.started_at.tzinfo is None
            or not isinstance(self.finished_at, datetime) or self.finished_at.tzinfo is None
            or self.finished_at < self.started_at
            or not isinstance(self.retry_scheduled, bool)
            or self.retry_scheduled and self.status != "FAILED"
            or self.status == "SUCCEEDED" and (
                self.response_context is not None or self.error_code is not None or self.error_type is not None
            )
            or self.status == "FAILED" and not self.error_code
            or self.error_code is not None and not isinstance(self.error_code, str)
            or self.error_type is not None and not isinstance(self.error_type, str)
            or self.usage is not None and not isinstance(self.usage, UsageMetrics)
        ):
            raise ValueError("stream attempt is invalid")
        if self.response_context is not None and (
            not isinstance(self.response_context, StagedContextProjection)
            or any(not isinstance(item, StagedContextInline) for item in self.response_context.items)
        ):
            raise ValueError("failed stream response must be independent of the transcript")

    def to_durable(self, response_context: ContextProjection | None) -> StreamAttemptRecord:
        return StreamAttemptRecord(
            stream_attempt_seq=self.stream_attempt_seq, status=self.status,
            started_at=self.started_at, finished_at=self.finished_at, duration_ns=self.duration_ns,
            client_request_start=self.client_request_start, client_request_end=self.client_request_end,
            response_context=response_context, usage=self.usage, error_code=self.error_code,
            error_type=self.error_type, retry_scheduled=self.retry_scheduled,
        )


@dataclass(frozen=True, slots=True)
class StagedModelInteraction:
    agent_run_id: str
    step_index: int
    model_request_seq: int
    purpose: str
    output_retry_index: int | None
    model: Mapping[str, str]
    request_context: StagedContextProjection | None
    request_envelope_digest: str | None
    response_context: StagedContextProjection | None
    status: str
    error_code: str | None
    duration_ns: int | None
    usage: UsageMetrics | None
    started_at: datetime
    finished_at: datetime | None
    attachments: tuple[Mapping[str, JsonValue], ...] = ()
    client_requests: tuple[ModelClientRequest, ...] | None = None
    stream_attempts: tuple[StagedStreamAttemptRecord, ...] | None = None
    reported_cache_read_tokens: int | None = None
    reported_cache_write_tokens: int | None = None

    def __post_init__(self) -> None:
        if (
            not self.agent_run_id
            or self.step_index < 0
            or self.model_request_seq < 1
            or self.purpose not in {"agent", "compaction"}
            or self.status not in {"RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"}
            or self.duration_ns is not None
            and self.duration_ns < 0
            or not isinstance(self.started_at, datetime)
            or self.started_at.tzinfo is None
            or self.finished_at is not None
            and (
                not isinstance(self.finished_at, datetime)
                or self.finished_at.tzinfo is None
            )
            or (self.request_context is None) != (self.request_envelope_digest is None)
            or self.request_envelope_digest is not None
            and (
                len(self.request_envelope_digest) != 64
                or any(
                    value not in "0123456789abcdef"
                    for value in self.request_envelope_digest
                )
            )
            or self.status in {"RUNNING", "INTERRUPTED"}
            and (
                self.started_at is None
                or self.response_context is not None
                or self.error_code is not None
                or self.duration_ns is not None
                or self.usage is not None
                or self.finished_at is not None
            )
            or self.status not in {"RUNNING", "INTERRUPTED"}
            and self.duration_ns is None
            or self.status == "SUCCEEDED"
            and self.response_context is None
            or self.status == "FAILED"
            and not self.error_code
            or self.status not in {"RUNNING", "INTERRUPTED"}
            and self.finished_at is None
        ):
            raise ValueError("staged model interaction is invalid")
        if self.request_context is not None and not isinstance(
            self.request_context, StagedContextProjection
        ):
            raise TypeError("staged request context is invalid")
        if self.response_context is not None and not isinstance(
            self.response_context,
            StagedContextProjection,
        ):
            raise TypeError("staged response context is invalid")
        if self.status == "RUNNING" and self.client_requests is not None:
            raise ValueError("unfinished model interaction cannot have client requests")
        if self.client_requests is not None and (
            not isinstance(self.client_requests, tuple)
            or any(not isinstance(value, ModelClientRequest) for value in self.client_requests)
        ):
            raise TypeError("staged client requests are invalid")
        if self.stream_attempts is not None:
            if self.status in {"RUNNING", "INTERRUPTED"}:
                raise ValueError("unfinished model interaction cannot have stream attempts")
            if not isinstance(self.stream_attempts, tuple) or any(
                not isinstance(value, StagedStreamAttemptRecord) for value in self.stream_attempts
            ):
                raise TypeError("stream attempts are invalid")
            previous_end = 0
            for sequence, attempt in enumerate(self.stream_attempts, 1):
                if (
                    attempt.stream_attempt_seq != sequence
                    or attempt.client_request_start < previous_end
                    or attempt.client_request_end > len(self.client_requests or ())
                    or attempt.response_context is not None and self.request_context is None
                ):
                    raise ValueError("stream attempt sequence or client range is invalid")
                previous_end = attempt.client_request_end
        object.__setattr__(self, "model", dict(self.model))
        normalized_attachments: list[Mapping[str, JsonValue]] = []
        for attachment in self.attachments:
            if not isinstance(attachment, Mapping):
                raise TypeError("staged model attachment fact is invalid")
            try:
                normalized = normalize_json_value(dict(attachment))
            except (TypeError, ValueError) as error:
                raise ValueError("staged model attachment fact is invalid") from error
            if not isinstance(normalized, dict):
                raise ValueError("staged model attachment fact is invalid")
            normalized_attachments.append(normalized)
        if self.response_context is not None and self.request_context is None and any(value.get("fact") == "included_in_request" for value in normalized_attachments):
            raise ValueError("direct result cannot claim prepared request attachments")
        object.__setattr__(self, "attachments", tuple(normalized_attachments))


    def payload_dependencies(self) -> tuple[tuple[str, int | None], ...]:
        """Content owned by this staged interaction, excluding durable references."""
        dependencies: dict[str, int | None] = {}
        if self.request_envelope_digest is not None:
            dependencies[self.request_envelope_digest] = None
        contexts = (self.request_context, self.response_context, *(
            attempt.response_context for attempt in self.stream_attempts or ()
        ))
        for context in contexts:
            if context is not None:
                for item in context.items:
                    if isinstance(item, StagedContextInline):
                        previous = dependencies.get(item.payload_digest)
                        if previous is not None and previous != item.size:
                            raise ValueError("staged payload has conflicting sizes")
                        dependencies[item.payload_digest] = item.size
        return tuple(dependencies.items())


PayloadIntern = Callable[[bytes], tuple[str, int]]


ResolvedModelInteraction = tuple[
    tuple[ModelMessage, ...] | None,
    tuple[ModelMessage, ...] | None,
    bytes | None,
    tuple[ModelClientRequest, ...] | None,
    tuple[tuple[ModelMessage, ...] | None, ...] | None,
]


def pair_relocated_interactions(
    interactions: Sequence[ModelInteractionRecord],
    resolved: Sequence[ResolvedModelInteraction],
) -> Iterator[tuple[ModelInteractionRecord, ResolvedModelInteraction]]:
    """Validate each resolved interaction in order before its destination prepares content."""
    if len(interactions) != len(resolved):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "step_archive", "reason": "relocated_interaction_count_mismatch"},
        )

    for interaction, (request, response, envelope, client_requests, stream_responses) in zip(
        interactions,
        resolved,
        strict=True,
    ):
        if (interaction.client_requests is None) != (client_requests is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "relocated_client_request_presence_mismatch"},
            )
        if ((interaction.stream_attempts is None) != (stream_responses is None)
            or stream_responses is not None and len(stream_responses) != len(interaction.stream_attempts)):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "step_archive", "reason": "relocated_stream_response_count_mismatch"},
            )
        yield interaction, (request, response, envelope, client_requests, stream_responses)


def build_context_projection(
    source: Sequence[ModelMessage],
    projected: Sequence[ModelMessage],
    intern_payload: PayloadIntern,
    *,
    source_refs: Sequence[StagedContextSource] | None = None,
    source_keys: Sequence[bytes] | None = None,
) -> StagedContextProjection:
    source_values = tuple(source)
    projected_values = tuple(projected)
    refs = (
        tuple(range(len(source_values)))
        if source_refs is None
        else tuple(source_refs)
    )
    if len(refs) != len(source_values):
        raise ValueError("context source references do not match source messages")
    keys = (
        tuple(_message_key(message) for message in source_values)
        if source_keys is None
        else tuple(source_keys)
    )
    if len(keys) != len(source_values):
        raise ValueError("context source keys do not match source messages")

    items: list[StagedContextItem] = []

    def append_source(ref: StagedContextSource) -> bool:
        if isinstance(ref, int) and not isinstance(ref, bool):
            if ref < 0:
                raise ValueError("local transcript source index cannot be negative")
            if items and isinstance(items[-1], StagedContextSpan):
                previous = items[-1]
                if previous.end == ref:
                    items[-1] = StagedContextSpan(previous.start, ref + 1)
                    return True
            items.append(StagedContextSpan(ref, ref + 1))
            return True
        if isinstance(ref, TranscriptMessageRef):
            if items and isinstance(items[-1], TranscriptSpanRef):
                previous = items[-1]
                if (
                    previous.source_domain is ref.source_domain
                    and previous.owner_id == ref.owner_id
                    and previous.end == ref.message_index
                ):
                    items[-1] = TranscriptSpanRef(
                        previous.source_domain,
                        previous.owner_id,
                        previous.start,
                        ref.message_index + 1,
                    )
                    return True
            items.append(
                TranscriptSpanRef(
                    ref.source_domain,
                    ref.owner_id,
                    ref.message_index,
                    ref.message_index + 1,
                )
            )
            return True
        if ref is not None:
            raise TypeError("context source reference is invalid")
        return False

    signatures: dict[bytes, list[int]] = {}
    for index, key in enumerate(keys):
        signatures.setdefault(key, []).append(index)
    for message in projected_values:
        key = _message_key(message)
        candidates = signatures.get(key, ())
        source_index = candidates[0] if len(candidates) == 1 else None
        if source_index is not None and append_source(refs[source_index]):
            continue
        items.append(StagedContextInline(*intern_payload(key)))
    return StagedContextProjection(tuple(items))


def build_inline_context_projection(
    messages: Sequence[ModelMessage],
    intern_payload: PayloadIntern,
) -> StagedContextProjection:
    return StagedContextProjection(
        tuple(
            StagedContextInline(*intern_payload(encode_model_messages((message,))))
            for message in messages
        )
    )

def context_projection_to_durable(
    projection: StagedContextProjection,
    *,
    owner_id: str,
    source_domain: PersistenceDomain,
    payload: Callable[[str], bytes],
    local_message_base: int = 0,
) -> ContextProjection:
    if local_message_base < 0:
        raise ValueError("local message base cannot be negative")
    items = []
    for item in projection.items:
        if isinstance(item, StagedContextSpan):
            items.append(
                TranscriptSpanRef(
                    source_domain,
                    owner_id,
                    local_message_base + item.start,
                    local_message_base + item.end,
                )
            )
        elif isinstance(item, TranscriptSpanRef):
            items.append(item)
        else:
            items.append(
                InlineContextBlock(
                    RuntimePayloadRef(
                        StoredPayload.inline_bytes(payload(item.payload_digest)),
                        source_domain,
                    )
                )
            )
    return ContextProjection(tuple(items))


def request_envelope(
    *,
    model_settings: ModelSettings | None,
    parameters: ModelRequestParameters,
    streaming: bool,
) -> tuple[JsonValue, bytes]:
    value: dict[str, JsonValue] = {
        "version": _ENVELOPE_VERSION,
        "streaming": streaming,
        # Headers can carry credentials; retain request semantics, never header values.
        "settings": _json_snapshot({key: value for key, value in (model_settings or {}).items()
                                    if key != "extra_headers"}),
        "parameters": _parameters_snapshot(parameters),
    }
    return value, canonical_json_bytes(value)


def project_public_messages(messages: Sequence[ModelMessage]) -> list[JsonValue]:
    values: list[JsonValue] = []
    for message in messages:
        value = _json_snapshot(message)
        _sanitize_binary(message, value)
        values.append(value)
    return values


def model_identity(model: object, *, route_id: str | None = None) -> dict[str, str]:
    return {
        "route_id": str(route_id or getattr(model, "model_id", "")),
        "system": str(getattr(model, "system", "")),
        "model_name": str(getattr(model, "model_name", "")),
    }


def model_response_projection(response: ModelResponse) -> JsonValue:
    value = _json_snapshot(response)
    _sanitize_binary(response, value)
    return value


def _message_key(message: ModelMessage) -> bytes:
    return encode_model_messages((message,))


def _json_snapshot(value: object) -> JsonValue:
    return cast(JsonValue, TypeAdapter(object).dump_python(value, mode="json", fallback=stable_json_snapshot))


def _parameters_snapshot(parameters: ModelRequestParameters) -> JsonValue:
    value: dict[str, JsonValue] = {}
    for name in (
        "function_tools",
        "tool_visibility",
        "revealed_tool_names",
        "deferred_capability_ids",
        "output_mode",
        "output_object",
        "output_tools",
        "prompted_output_template",
        "allow_text_output",
        "allow_image_output",
        "instruction_parts",
        "thinking",
    ):
        raw = getattr(parameters, name)
        if isinstance(raw, (set, frozenset)):
            raw = sorted(raw)
        value[name] = _json_snapshot(raw)
    native_tools: list[JsonValue] = []
    for tool in parameters.native_tools:
        snapshot = _json_snapshot(tool)
        if not isinstance(snapshot, Mapping):
            raise TypeError("native tool observation is not a mapping")
        native_tools.append(
            {
                "kind": str(getattr(tool, "kind", "native")),
                "name": str(getattr(tool, "name", type(tool).__name__)),
                **dict(snapshot),
            }
        )
    value["native_tools"] = native_tools
    return value


def _sanitize_binary(source: object, value: JsonValue) -> None:
    if isinstance(source, BinaryContent):
        if not isinstance(value, dict):
            raise TypeError("binary content observation is not a mapping")
        value.pop("data", None)
        value["size"] = len(source.data)
        value["digest"] = hashlib.sha256(source.data).hexdigest()
        return
    if isinstance(source, Mapping) and isinstance(value, dict):
        for key, item in source.items():
            if isinstance(key, str) and key in value:
                _sanitize_binary(item, value[key])
        return
    if isinstance(source, (list, tuple)) and isinstance(value, list):
        for item, projected in zip(source, value, strict=False):
            _sanitize_binary(item, projected)
        return
    if is_dataclass(source) and isinstance(value, dict):
        for field in fields(source):
            if field.name in value:
                _sanitize_binary(getattr(source, field.name), value[field.name])


__all__ = [
    "ResolvedModelInteraction",
    "StagedContextInline",
    "StagedContextItem",
    "StagedContextProjection",
    "StagedContextSpan",
    "StagedContextSource",
    "StagedModelInteraction",
    "StagedStreamAttemptRecord",
    "build_context_projection",
    "build_inline_context_projection",
    "model_identity",
    "model_response_projection",
    "pair_relocated_interactions",
    "project_public_messages",
    "request_envelope",
]
