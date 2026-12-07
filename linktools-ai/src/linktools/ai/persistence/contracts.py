#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime persistence contracts and immutable records.

This module contains no backend, filesystem, database, or workflow code.  It
is the single semantic boundary shared by the local and SQL implementations.
"""

from __future__ import annotations

from ._archive import ArchiveRoot
from ._message_root import NativeMessageRoot
from ..execution import (
    RuntimePayloadRef,
    PendingDeferredCall,
    PendingToolContinuation,
    ExecutionRecoveryState,
    RecoveryHandoffPhase,
    RecoveryTerminalOutcome,
    RecoveryConversationIntent,
    RecoveryTerminalHandoff,
    ExecutionRecoveryDetail,

    StoredUserInput,
    ExecutionRecord,
    ExecutionControlRecord,
    ExecutionStartClaim,
    ExecutionStartUnknownCommit,
    ExecutionCancelRequestCommit,
    ExecutionStartReservation,
    ExecutionStartReservationResult,
    IdempotencyRecord,
    ResultRecord,
    ExecutionTerminalCommit,
    IdempotencyTerminalUpdate,
    OperationTerminalUpdate,
    ExecutionTerminalCommitResult,
)

import binascii
import json
from ..session import SessionRepository as SessionRepositoryContract
from ..execution import ExecutionMetadataRecord, ExecutionResultRecord, ExecutionRetentionRecord, ExecutionTimelineRecord, ExecutionView
from ..session import (ConversationCursor, SessionRecord, SessionTurnRef, SessionTurnCommit)

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Protocol, TypeVar, runtime_checkable

from pydantic_ai.messages import ModelMessage
from pydantic_ai_harness.step_persistence import ToolEffectRecord

from ..agent import AgentBindingContract
from ..asset import AssetVersionRef
from ..evaluation import (
    CaseContract, CaseRef, ComparisonReport, DatasetContract, DatasetRef,
    EvaluationReport, EvaluationReadCutoff, EvidenceBundle, EvidenceRef,
)
from ._evaluation_records import (
    EvaluationLaunchIntent, EvaluationRecord, EvaluationTrialEvidence, EvaluationSlotDisposition, EvaluationCleanupRecord,
)
from ..core import (
    BudgetUsage,
    RunBudget,
    ApprovalDecision,
    ApprovalStatus,
    ExecutionEventType,
    ExecutionLineageKind,
    ExecutionMode,
    ExecutionStatus,
    ExternalCallStatus,
    IdempotencyStatus,
    JsonValue,
    ImmutableJsonMapping,
    OperationLedgerInput,
    OperationLedgerRecord,
    Principal,
    OperationStatus,
    Page,
    ResourceKind,
    ResourceRef,
    SessionStatus,
    StopReason,
    ThinkingValue,
    ToolOperationStatus,
    UsageMetrics,
    canonical_sha256,
    normalize_correlation,
    normalize_execution_mode,
    normalize_thinking,
    validate_agent_id,
    validate_lease_owner,
    validate_memory_scope,
    validate_resource_id,
    validate_task_graph_id,
    validate_idempotency_key,
    validate_tenant_id,
    validate_tool_operation_id,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..spec import CapabilityRef
from ..storage import ObjectRef, StoredPayload
from ..task import (
    TaskBindingContract,
    TaskEvent,
    TaskGraph,
    TaskGraphAdmission,
    TaskGraphSubmission,
    TaskSubmissionRef,
    TaskGraphInspection,
    TaskGraphLaunch,
    TaskGraphState,
    TaskGraphView,
    TaskLease,
    TaskNode,
    TaskNodeView,
    TaskResultRecord,
    TaskResultRef,
    TaskRef,
    TaskTerminalRecord,
)
from ..workspace import validate_workspace_path
from ._plan import PersistenceDomain

if TYPE_CHECKING:
    from ._archive import ContentArchive, PreparedArchive
    from .state import Observed, StateGroupTransaction, StateStore, StateTransaction, StoredRecord


def _validate_transcript_index(value: int, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (1 if positive else 0) <= value <= (1 << 63) - 1
    ):
        raise ValueError("transcript index is outside the signed 64-bit range")


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _normalize_model_attachment_fact(
    value: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    required = {
        "fact",
        "attachment_id",
        "source",
        "media_type",
        "size",
        "digest",
        "content_key",
        "position",
        "call_id",
        "input_identifier",
    }
    allowed = required
    fields = set(value)
    if not required.issubset(fields) or not fields.issubset(allowed):
        raise ValueError("model attachment fact fields are invalid")
    fact = value.get("fact")
    attachment_id = value.get("attachment_id")
    source = value.get("source")
    media_type = value.get("media_type")
    size = value.get("size")
    digest = value.get("digest")
    content_key = value.get("content_key")
    input_identifier = value.get("input_identifier")
    position = value.get("position")
    call_id = value.get("call_id")
    if (
        fact not in {"accepted", "included_in_request"}
        or not _is_sha256(attachment_id)
        or not isinstance(source, str)
        or not source
        or media_type is not None
        and (not isinstance(media_type, str) or not media_type)
        or size is not None
        and (isinstance(size, bool) or not isinstance(size, int) or size < 0)
        or digest is not None
        and not _is_sha256(digest)
        or not _is_sha256(content_key)
        or input_identifier is not None
        and not isinstance(input_identifier, str)
        or isinstance(position, bool)
        or not isinstance(position, int)
        or position < 0
        or call_id is not None
        and (not isinstance(call_id, str) or not call_id)
    ):
        raise ValueError("model attachment fact is invalid")
    return dict(value)


def _validate_tool_arguments_payload(
    arguments_digest: str,
    payload: StoredPayload | None,
) -> None:
    if payload is not None and payload.digest != arguments_digest:
        raise ValueError("tool arguments payload does not match its digest")


def decode_tool_operation_failure(
    error_code: str | None,
    error_payload: StoredPayload | None,
) -> str:
    """Decode the diagnostic message from the durable tool-failure contract."""
    return decode_tool_operation_failure_receipt(error_code, error_payload)[0]


def decode_tool_operation_failure_receipt(
    error_code: str | None,
    error_payload: StoredPayload | None,
) -> tuple[str, dict[str, JsonValue] | None]:
    """Decode a durable failure and its optional model-facing fields."""
    if (
        error_code
        not in {
            ErrorCode.TOOL_RETRY_REQUIRED.value,
            ErrorCode.TOOL_EXECUTION_FAILED.value,
        }
        or not isinstance(error_payload, StoredPayload)
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_contract", "reason": "tool_failure_code_or_payload_invalid"},
        )
    if error_payload.kind != "inline" or error_payload.encoding != "base64":
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_contract", "reason": "tool_failure_payload_layout_invalid"},
        )
    try:
        raw = error_payload.decode()
        value = json.loads(raw.decode("utf-8"))
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        binascii.Error,
    ) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_contract", "reason": "tool_failure_payload_decode_failed"},
        ) from error
    if not isinstance(value, dict):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_contract", "reason": "tool_failure_payload_not_mapping"},
        )
    version = value.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    fields = {"version", "kind", "message"}
    details = value.get("details")
    if set(value) != fields and (
        set(value) != fields | {"details"}
        or error_code != ErrorCode.TOOL_EXECUTION_FAILED.value
        or not isinstance(details, dict) or not details or "error" in details
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_contract", "reason": "tool_failure_payload_fields_invalid"},
        )
    kind = value.get("kind")
    message = value.get("message")
    expected_kind = (
        "tool_call_rejected"
        if error_code == ErrorCode.TOOL_RETRY_REQUIRED.value
        else "tool_call_failed"
    )
    if (
        not isinstance(kind, str)
        or kind != expected_kind
        or not isinstance(message, str)
        or not message.strip()
        or len(message) > 2048
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "persistence_contract", "reason": "tool_failure_kind_or_message_invalid"},
        )

    return message, details


@dataclass(frozen=True, slots=True)
class ConversationHistorySegmentRef:
    """Freeze one source history's visible message prefix at fork time."""

    owner_history_id: str
    through_local_message_count: int

    def __post_init__(self) -> None:
        if self.through_local_message_count < 0:
            raise ValueError("history segment message count cannot be negative")
        if not self.owner_history_id:
            raise ValueError("history segment owner cannot be empty")


@dataclass(frozen=True, slots=True)
class ConversationHistoryIndexNodeRecord:
    """Skew-heap tree node doubling as one forest cell.

    ``tree_*`` counters aggregate the message tree rooted here;
    ``next_forest_id`` links forest cells for lazy prefix resolution.
    """

    node_id: str
    segment: ConversationHistorySegmentRef
    tree_segment_count: int
    tree_message_count: int
    left_tree_id: str | None
    right_tree_id: str | None
    next_forest_id: str | None

    def __post_init__(self) -> None:
        if self.tree_segment_count < 1:
            raise ValueError("index node must cover at least one segment")
        if self.tree_message_count < self.segment.through_local_message_count:
            raise ValueError("index node counters cannot undercut its segment")
        if self.tree_segment_count == 1 and (
            self.left_tree_id is not None or self.right_tree_id is not None
        ):
            raise ValueError("leaf index node cannot have children")


class TranscriptOrigin(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    RAW = "raw"
    UNKNOWN = "unknown"


class TranscriptOwnerDomain(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    CONVERSATION = "conversation"
    TRACE = "trace"
    CHECKPOINT = "checkpoint"


@dataclass(frozen=True, slots=True)
class TaskPreparedInputRecord:
    graph_id: str
    node_id: str
    tenant_id: str
    admission_digest: str
    task_ref: TaskRef
    input_identity: str
    source_refs: tuple[tuple[str, TaskResultRef], ...]
    stored_user_input: StoredUserInput
    final_input_digest: str
    request_identity: str
    published_fence: int

    def __post_init__(self) -> None:
        try:
            validate_task_graph_id(self.graph_id)
            validate_resource_id(self.node_id)
        except AIError as error:
            raise ValueError("prepared task identity is invalid") from error
        validate_tenant_id(self.tenant_id)
        digests = (
            self.admission_digest,
            self.input_identity,
            self.final_input_digest,
            self.request_identity,
        )
        if (
            not isinstance(self.graph_id, str)
            or not self.graph_id
            or not isinstance(self.node_id, str)
            or not self.node_id
            or any(not _is_sha256(value) for value in digests)
            or not isinstance(self.task_ref, TaskRef)
            or not isinstance(self.stored_user_input, StoredUserInput)
            or isinstance(self.published_fence, bool)
            or not isinstance(self.published_fence, int)
            or self.published_fence < 1
            or not isinstance(self.source_refs, tuple)
        ):
            raise ValueError("prepared Task input is invalid")
        names: set[str] = set()
        previous = ""
        for name, reference in self.source_refs:
            if (
                not isinstance(name, str)
                or not name
                or name in names
                or name < previous
                or not isinstance(reference, TaskResultRef)
                or reference.tenant_id != self.tenant_id
            ):
                raise ValueError("prepared Task input sources are invalid")
            names.add(name)
            previous = name


@dataclass(frozen=True, slots=True)
class TranscriptChunk:
    owner_id: str
    first_message_index: int
    message_count: int
    origin: TranscriptOrigin
    codec: str
    raw_digest: str
    raw_size: int
    content: ArchiveRoot | NativeMessageRoot

    def __post_init__(self) -> None:
        _validate_transcript_index(self.first_message_index)
        _validate_transcript_index(self.message_count)


class TranscriptSeekDimension(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    MESSAGE = "message"


@dataclass(frozen=True, slots=True)
class TranscriptHeadRecord:
    """Sole mutable head of one owner's raw transcript stream.

    Chunk facts are immutable and content-addressed; counts on this head are
    the only authoritative totals.
    """

    owner_domain: TranscriptOwnerDomain
    owner_id: str
    message_count: int
    chunk_count: int
    quality: HistoryQuality
    pending: RuntimePayloadRef | None = None
    pending_part_count: int = 0

    def __post_init__(self) -> None:
        _validate_transcript_index(self.message_count)
        _validate_transcript_index(self.chunk_count)
        _validate_transcript_index(self.pending_part_count)
        if self.message_count < 0 or self.chunk_count < 0:
            raise ValueError("transcript head counts cannot be negative")
        if not self.owner_id:
            raise ValueError("transcript head owner cannot be empty")
        if (
            isinstance(self.pending_part_count, bool)
            or not isinstance(self.pending_part_count, int)
            or self.pending_part_count < 0
            or (self.pending is None) != (self.pending_part_count == 0)
        ):
            raise ValueError("transcript pending parts are invalid")


@dataclass(frozen=True, slots=True)
class TranscriptSeekRecord:
    """Boundary fact enabling O(1) positioning within one seek dimension."""

    owner_id: str
    dimension: TranscriptSeekDimension
    block_start: int
    fact_sequence: int
    chunk_first_message_index: int

    def __post_init__(self) -> None:
        _validate_transcript_index(self.block_start)
        _validate_transcript_index(self.fact_sequence, positive=True)
        _validate_transcript_index(self.chunk_first_message_index)
        if self.block_start < 0 or self.fact_sequence < 1:
            raise ValueError("transcript seek boundary values are invalid")
        if self.chunk_first_message_index < 0:
            raise ValueError("transcript seek chunk offsets cannot be negative")
        if not self.owner_id:
            raise ValueError("transcript seek owner cannot be empty")


@dataclass(frozen=True, slots=True)
class TranscriptSpanRef:
    source_domain: PersistenceDomain
    owner_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class TranscriptMessageRef:
    source_domain: PersistenceDomain
    owner_id: str
    message_index: int

    def __post_init__(self) -> None:
        _validate_transcript_index(self.message_index)
        if self.message_index < 0:
            raise ValueError("transcript message index cannot be negative")


@dataclass(frozen=True, slots=True)
class LoadedContextMessage:
    message: ModelMessage
    source: TranscriptMessageRef | None


@dataclass(frozen=True, slots=True)
class LoadedModelContext:
    messages: tuple[LoadedContextMessage, ...]
    archive_root: ArchiveRoot | NativeMessageRoot | None = field(default=None, compare=False)
    archive_digest: str | None = field(default=None, compare=False)
    archive_frontier: tuple[StoredRecord, ...] = field(default=(), compare=False, repr=False)

    def model_messages(self) -> tuple[ModelMessage, ...]:
        return tuple(value.message for value in self.messages)


@dataclass(frozen=True, slots=True)
class InlineContextBlock:
    content: RuntimePayloadRef


@dataclass(frozen=True, slots=True)
class ArchivedContextBlock:
    root: ArchiveRoot | NativeMessageRoot
    raw_digest: str
    raw_size: int

    def __post_init__(self) -> None:
        if (not isinstance(self.root, (ArchiveRoot, NativeMessageRoot))
                or not isinstance(self.raw_digest, str) or len(self.raw_digest) != 64
                or any(value not in "0123456789abcdef" for value in self.raw_digest)
                or isinstance(self.raw_size, bool) or not isinstance(self.raw_size, int)
                or self.raw_size < 2):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_contract", "reason": "transcript_block_metadata_invalid"},
            )


ContextProjectionItem = TranscriptSpanRef | InlineContextBlock | ArchivedContextBlock


@dataclass(frozen=True, slots=True)
class ContextProjection:
    items: tuple[ContextProjectionItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple) or any(
            not isinstance(item, (TranscriptSpanRef, InlineContextBlock, ArchivedContextBlock))
            for item in self.items
        ):
            raise TypeError("context projection items are invalid")

    @property
    def digest(self) -> str:
        identities: list[JsonValue] = []
        for item in self.items:
            if isinstance(item, TranscriptSpanRef):
                identities.append(
                    {
                        "kind": "transcript",
                        "source_domain": item.source_domain.value,
                        "owner_id": item.owner_id,
                        "start": item.start,
                        "end": item.end,
                    }
                )
                continue
            identities.append(
                {
                    "kind": "inline",
                    "digest": item.raw_digest if isinstance(item, ArchivedContextBlock) else item.content.payload.digest,
                    "size": item.raw_size if isinstance(item, ArchivedContextBlock) else item.content.payload.size,
                }
            )
        return canonical_sha256(
            {"contract": "context-projection-v1", "items": identities}
        )


@dataclass(frozen=True, slots=True)
class ModelClientBodyRef:
    """Original client bytes with decoded integrity and stored payload ownership."""

    codec: str
    raw_digest: str
    raw_size: int
    content: RuntimePayloadRef | ArchiveRoot

    def __post_init__(self) -> None:
        if (
            self.codec not in {"raw", "zlib"}
            or not isinstance(self.raw_digest, str)
            or len(self.raw_digest) != 64
            or any(value not in "0123456789abcdef" for value in self.raw_digest)
            or isinstance(self.raw_size, bool)
            or not isinstance(self.raw_size, int)
            or self.raw_size < 0
            or not isinstance(self.content, (RuntimePayloadRef, ArchiveRoot))
            or isinstance(self.content, ArchiveRoot) and (self.content.count != 1 or self.codec != "raw")
        ):
            raise ValueError("model client body reference is invalid")


@dataclass(frozen=True, slots=True)
class ModelClientResponseRef:
    body: ModelClientBodyRef | None
    status_code: int
    format: str
    content_encoding: str | None
    complete: bool
    capture_error: str | None = None

    def __post_init__(self) -> None:
        if (
            self.body is not None and not isinstance(self.body, ModelClientBodyRef)
            or isinstance(self.status_code, bool)
            or not isinstance(self.status_code, int)
            or self.format not in {"json", "sse", "unknown"}
            or self.content_encoding is not None and not isinstance(self.content_encoding, str)
            or self.capture_error is not None and not isinstance(self.capture_error, str)
            or not isinstance(self.complete, bool)
            or self.complete and self.capture_error is not None
        ):
            raise ValueError("model client response reference is invalid")


@dataclass(frozen=True, slots=True)
class ModelClientRequestRef:
    """One observed HTTP attempt within its owning logical model request."""

    api: str
    body: ModelClientBodyRef | None
    capture_error: str | None = None
    response: ModelClientResponseRef | None = None
    record_http_bodies: bool = True
    diagnostics: Mapping[str, JsonValue] | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.api, str)
            or not self.api
            or self.capture_error is not None and not isinstance(self.capture_error, str)
            or not isinstance(self.record_http_bodies, bool)
            or self.response is not None and not isinstance(self.response, ModelClientResponseRef)
            or not self.record_http_bodies and (
                self.body is not None or self.response is not None and self.response.body is not None
            )
            or self.body is not None and not isinstance(self.body, ModelClientBodyRef)
        ):
            raise ValueError("model client request reference is invalid")
        if self.diagnostics is not None:
            object.__setattr__(self, "diagnostics", ImmutableJsonMapping(self.diagnostics))


@dataclass(frozen=True, slots=True)
class StreamAttemptRecord:
    """One completed SDK stream invocation; several successful segments may contribute.

    The logical interaction owns its canonical response; failed partials are
    independent trace evidence rather than conversation history.
    """

    stream_attempt_seq: int
    status: str
    started_at: datetime
    finished_at: datetime
    duration_ns: int
    client_request_start: int
    client_request_end: int
    response_context: ContextProjection | None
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
            not isinstance(self.response_context, ContextProjection)
            or any(isinstance(item, TranscriptSpanRef) for item in self.response_context.items)
        ):
            raise ValueError("failed stream response must be independent of the transcript")


@dataclass(frozen=True, slots=True)
class ModelInteractionRecord:
    """Canonical lifecycle of one admitted logical model request.

    request_context and request_envelope jointly record observed managed request
    preparation. Both may be absent even with a received response; this does not
    identify a cache or exclude external network calls.

    client_requests is absent for uncaptured history; an empty tuple means the
    completed observation scope saw no client dispatch. Array positions belong
    only to actual client dispatches within this logical request. Stream attempt
    identities are separate; their partial response bodies are trace-only and
    never become transcript messages or checkpoint working context.
    """

    agent_run_id: str
    step_index: int
    model_request_seq: int
    purpose: str
    output_retry_index: int | None
    model: Mapping[str, str]
    request_context: ContextProjection | None
    request_envelope: RuntimePayloadRef | None
    response_context: ContextProjection | None
    status: str
    error_code: str | None
    duration_ns: int | None
    usage: UsageMetrics | None
    started_at: datetime
    finished_at: datetime | None
    attachments: tuple[Mapping[str, JsonValue], ...] = ()
    client_requests: tuple[ModelClientRequestRef, ...] | None = None
    stream_attempts: tuple[StreamAttemptRecord, ...] | None = None
    reported_cache_read_tokens: int | None = None
    reported_cache_write_tokens: int | None = None

    def __post_init__(self) -> None:
        try:
            validate_resource_id(self.agent_run_id)
        except AIError as error:
            raise ValueError("model interaction owner identity is invalid") from error
        _validate_transcript_index(self.step_index)
        _validate_transcript_index(self.model_request_seq, positive=True)
        if self.output_retry_index is not None:
            _validate_transcript_index(self.output_retry_index)
        if (
            not self.agent_run_id
            or self.step_index < 0
            or self.model_request_seq < 1
            or self.purpose not in {"agent", "compaction"}
            or self.status not in {"RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"}
            or self.duration_ns is not None and self.duration_ns < 0
            or not isinstance(self.started_at, datetime)
            or self.started_at.tzinfo is None
            or self.finished_at is not None and (
                not isinstance(self.finished_at, datetime)
                or self.finished_at.tzinfo is None
            )
            or self.request_context is not None
            and not isinstance(self.request_context, ContextProjection)
            or self.request_envelope is not None
            and not isinstance(self.request_envelope, RuntimePayloadRef)
            or (self.request_context is None) != (self.request_envelope is None)
            or self.response_context is not None
            and not isinstance(self.response_context, ContextProjection)
            or self.client_requests is not None and (
                not isinstance(self.client_requests, tuple)
                or any(not isinstance(value, ModelClientRequestRef) for value in self.client_requests)
            )
        ):
            raise ValueError("model interaction record is invalid")
        if self.status == "RUNNING" and self.client_requests is not None:
            raise ValueError("unfinished model interaction cannot have client requests")
        if self.status in {"RUNNING", "INTERRUPTED"} and (
            self.response_context is not None
            or self.error_code is not None
            or self.duration_ns is not None
            or self.usage is not None
            or self.finished_at is not None
        ):
            raise ValueError("unfinished model interaction cannot have terminal data")
        if self.status not in {"RUNNING", "INTERRUPTED"} and (
            self.duration_ns is None or self.finished_at is None
        ):
            raise ValueError("terminal model interaction needs completion data")
        if self.status == "SUCCEEDED" and self.response_context is None:
            raise ValueError("successful model interaction needs response context")
        if self.status == "FAILED" and not self.error_code:
            raise ValueError("failed model interaction needs an error code")
        if self.stream_attempts is not None:
            if self.status in {"RUNNING", "INTERRUPTED"}:
                raise ValueError("unfinished model interaction cannot have stream attempts")
            if not isinstance(self.stream_attempts, tuple) or any(
                not isinstance(value, StreamAttemptRecord) for value in self.stream_attempts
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
        object.__setattr__(
            self,
            "attachments",
            tuple(_normalize_model_attachment_fact(value) for value in self.attachments),
        )

        if self.response_context is not None and self.request_context is None and any(value["fact"] == "included_in_request" for value in self.attachments):
            raise ValueError("direct result cannot claim prepared request attachments")

    def validate_storage_domain(self, domain: PersistenceDomain) -> None:
        """Failed response bodies belong only to the trace retention domain."""
        if domain is not PersistenceDomain.TRACE and (
            any(attempt.response_context is not None for attempt in self.stream_attempts or ())
            or self.stream_attempts and self.status != "SUCCEEDED" and self.response_context is not None
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_contract", "reason": "model_interaction_context_outside_trace"},
            )

    def validate_successor(self, successor: "ModelInteractionRecord") -> None:
        """Reject identity drift, request rewrites, and changes after completion."""
        if self == successor:
            return
        if self.status != "RUNNING" or (
            self.agent_run_id,
            self.step_index,
            self.model_request_seq,
            self.purpose,
            self.output_retry_index,
            self.started_at,
        ) != (
            successor.agent_run_id,
            successor.step_index,
            successor.model_request_seq,
            successor.purpose,
            successor.output_retry_index,
            successor.started_at,
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "persistence_contract", "reason": "model_interaction_successor_identity_mismatch"},
            )
        if self.request_context is not None:
            if (
                self.model,
                self.request_context,
                self.request_envelope,
                self.attachments,
            ) != (
                successor.model,
                successor.request_context,
                successor.request_envelope,
                successor.attachments,
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "persistence_contract", "reason": "model_interaction_request_changed"},
                )


@dataclass(frozen=True, slots=True)
class StoredAgentRunCheckpoint:
    agent_run_id: str
    step_index: int
    timestamp: datetime
    state: str
    projection: ContextProjection
    transcript_message_count: int
    has_context_projection: bool = False
    pending_request_index: int | None = None
    output_retries_used: int | None = None

    @property
    def projection_digest(self) -> str:
        return self.projection.digest

    def __post_init__(self) -> None:
        if self.output_retries_used is not None and (
            type(self.output_retries_used) is not int or self.output_retries_used < 0
        ):
            raise ValueError("stored checkpoint output retry count is invalid")
        if not isinstance(self.projection, ContextProjection):
            raise ValueError("stored checkpoint projection is invalid")
        if (
            isinstance(self.transcript_message_count, bool)
            or not isinstance(self.transcript_message_count, int)
            or self.transcript_message_count < 0
        ):
            raise ValueError("stored checkpoint transcript boundary is invalid")
        if self.pending_request_index is not None and (
            isinstance(self.pending_request_index, bool)
            or not isinstance(self.pending_request_index, int)
            or self.pending_request_index < 0
        ):
            raise ValueError("stored checkpoint pending request index is invalid")


class HistoryQuality(str, Enum):
    __str__ = str.__str__
    __format__ = str.__format__
    COMPLETE = "complete"
    CONSERVATIVE = "conservative"


@dataclass(frozen=True, slots=True)
class ConversationHistoryRecord:
    """Immutable branch descriptor with a message-only inherited prefix."""

    history_id: str
    session_id: str
    parent_history_id: str | None
    prefix_index_head_id: str | None
    inherited_message_count: int

    def __post_init__(self) -> None:
        if self.inherited_message_count < 0:
            raise ValueError("inherited message count cannot be negative")
        if not self.history_id or not self.session_id:
            raise ValueError("history descriptor identity cannot be empty")
        if self.parent_history_id is None:
            if (
                self.prefix_index_head_id is not None
                or self.inherited_message_count != 0
            ):
                raise ValueError("root history cannot inherit messages")
        elif self.prefix_index_head_id is None and self.inherited_message_count != 0:
            raise ValueError("forked history with content requires a prefix head")


@dataclass(frozen=True, slots=True)
class ExecutionCandidate:
    record: ExecutionRecord
    cursor: str


@dataclass(frozen=True, slots=True)
class ExecutionCandidatePage:
    items: tuple[ExecutionCandidate, ...]
    has_more: bool


@dataclass(frozen=True, slots=True)
class ExecutionMetadataCandidate:
    record: ExecutionMetadataRecord
    cursor: str


@dataclass(frozen=True, slots=True)
class ExecutionMetadataCandidatePage:
    items: tuple[ExecutionMetadataCandidate, ...]
    has_more: bool


@dataclass(frozen=True, slots=True)
class ExecutionViewCandidate:
    view: ExecutionView
    cursor: str


@dataclass(frozen=True, slots=True)
class ExecutionViewCandidatePage:
    items: tuple[ExecutionViewCandidate, ...]
    has_more: bool


@dataclass(frozen=True, slots=True)
class ExecutionRunSealHead:
    agent_run_id: str
    event_count: int
    checkpoint_count: int
    transcript_message_count: int
    projection_digest: str
    interaction_count: int = 0

    def __post_init__(self) -> None:
        if any(
            value < 0
            for value in (
                self.event_count,
                self.checkpoint_count,
                self.transcript_message_count,
                self.interaction_count,
            )
        ):
            raise ValueError("execution run seal counts cannot be negative")
        if not self.agent_run_id or not self.projection_digest:
            raise ValueError("execution run seal identity cannot be empty")


@dataclass(frozen=True, slots=True)
class ExecutionHistorySealRecord:
    execution_id: str
    run_heads: tuple[ExecutionRunSealHead, ...]
    execution_event_high_water: int

    def __post_init__(self) -> None:
        if self.execution_event_high_water < 0:
            raise ValueError("execution history seal values are invalid")
        if not self.execution_id:
            raise ValueError("execution history seal identity cannot be empty")
        agent_run_ids = tuple(head.agent_run_id for head in self.run_heads)
        if agent_run_ids != tuple(sorted(agent_run_ids)) or len(agent_run_ids) != len(set(agent_run_ids)):
            raise ValueError("execution history seal heads must be sorted and unique")

    @property
    def seal_digest(self) -> str:
        return canonical_sha256(
            {
                "execution_id": self.execution_id,
                "run_heads": [
                    {
                        "agent_run_id": head.agent_run_id,
                        "event_count": head.event_count,
                        "checkpoint_count": head.checkpoint_count,
                        "transcript_message_count": head.transcript_message_count,
                        "interaction_count": head.interaction_count,
                        "projection_digest": head.projection_digest,
                    }
                    for head in self.run_heads
                ],
                "execution_event_high_water": self.execution_event_high_water,
            }
        )


@dataclass(frozen=True, slots=True)
class AgentAttemptClaim:
    execution_id: str
    expected_execution_revision: int
    expected_agent_run_seq: int
    expected_recovery_state: ExecutionRecoveryState


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    memory_id: str
    memory_scope: str = field(repr=False)
    content: StoredPayload
    metadata: Mapping[str, JsonValue]
    revision: int
    created_at: datetime
    updated_at: datetime
    transient_execution_id: str | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        self.scope_components(self.memory_scope, self.transient_execution_id)

    @classmethod
    def scope_components(
        cls, memory_scope: str, transient_execution_id: str | None = None,
    ) -> tuple[str, ...]:
        try:
            validate_memory_scope(memory_scope)
            if transient_execution_id is not None:
                validate_resource_id(transient_execution_id)
        except AIError as error:
            raise ValueError("memory scope identity is invalid") from error
        if transient_execution_id is None:
            return ("persistent", memory_scope)
        return ("transient", memory_scope, transient_execution_id)


@dataclass(frozen=True, slots=True)
class ExecutionObservationRecord:
    """Current model-observation coverage without binding or result bodies."""

    execution_id: str
    agent_run_seq: int
    durable_trace: bool
    status: ExecutionStatus


@dataclass(frozen=True, slots=True)
class ExecutionAttachmentInput:
    """One owner's accepted input and its execution coverage, without results."""

    observation: ExecutionObservationRecord
    is_task: bool
    stored_user_input: StoredUserInput


@dataclass(frozen=True, slots=True)
class ExecutionMembershipRecord:
    """Current session membership without input, result or recovery bodies."""

    execution_id: str
    session_id: str | None
    parent_execution_id: str | None
    principal_id: str
    principal_kind: str
    status: ExecutionStatus
    created_at: datetime
    completed_at: datetime | None


@dataclass(frozen=True, slots=True)
class PendingOperationSource:
    """Immutable admission projection, independent of the later effect outcome."""

    tool_operation_id: str
    execution_id: str
    tool_call_id: str
    tool_name: str
    arguments_payload: StoredPayload
    capability_ref: CapabilityRef | None


@dataclass(frozen=True, slots=True)
class ToolOperationMetadata:
    """Canonical effect identity and status for history, without payload bodies."""

    tool_operation_id: str
    execution_id: str
    tool_call_id: str
    status: ToolOperationStatus


@dataclass(frozen=True, slots=True)
class ToolOperationRecord:
    """One authorized effect fact and its replay-safe terminal outcome."""

    tool_operation_id: str
    execution_id: str
    agent_run_id: str
    tool_call_id: str
    tool_name: str
    arguments_digest: str
    binding_digest: str
    replay_safe: bool
    status: ToolOperationStatus
    owner: str | None
    fence: int
    error_code: str | None
    created_at: datetime
    updated_at: datetime
    producer_generation: int | None = None
    arguments_payload: StoredPayload | None = None
    result_payload: StoredPayload | None = None
    error_payload: StoredPayload | None = None
    effect_started_at: datetime | None = None
    effect_ended_at: datetime | None = None
    effect_idempotency_key: str | None = None
    effect_summary: str | None = None
    capability_ref: CapabilityRef | None = None

    def __post_init__(self) -> None:
        if self.capability_ref is not None and not isinstance(self.capability_ref, CapabilityRef):
            raise ValueError("admitted capability reference is invalid")
        if self.producer_generation is not None and (
            isinstance(self.producer_generation, bool)
            or not isinstance(self.producer_generation, int)
            or self.producer_generation < 1
        ):
            raise ValueError("tool producer generation is invalid")
        if (not isinstance(self.status, ToolOperationStatus)
                or not isinstance(self.arguments_digest, str)
                or not isinstance(self.replay_safe, bool)):
            raise ValueError("admitted tool operation is incomplete")
        _validate_tool_arguments_payload(self.arguments_digest, self.arguments_payload)
        if self.status in {
            ToolOperationStatus.PENDING,
            ToolOperationStatus.CLAIMED,
            ToolOperationStatus.CANCELLED,
        }:
            if (
                self.result_payload is not None
                or self.error_code is not None
                or self.error_payload is not None
            ):
                raise ValueError("tool operation state cannot carry a terminal payload")
        elif self.status is ToolOperationStatus.COMPLETED:
            if (
                self.result_payload is None
                or self.error_code is not None
                or self.error_payload is not None
            ):
                raise ValueError("completed tool operation payload is invalid")
        elif self.status is ToolOperationStatus.FAILED:
            if self.result_payload is not None:
                raise ValueError("failed tool operation cannot carry a result payload")
            try:
                decode_tool_operation_failure(
                    self.error_code,
                    self.error_payload,
                )
            except AIError as error:
                if error.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED:
                    raise
                raise ValueError("tool failure contract is invalid") from error
        elif self.status is ToolOperationStatus.EFFECT_UNKNOWN:
            if (
                self.result_payload is not None
                or self.error_payload is not None
                or self.error_code
                not in {None, ErrorCode.TOOL_EFFECT_UNKNOWN.value}
            ):
                raise ValueError("unknown-effect tool operation payload is invalid")
        else:
            raise ValueError("tool operation status is invalid")
        try:
            validate_tool_operation_id(self.tool_operation_id)
            validate_resource_id(self.execution_id)
            validate_resource_id(self.agent_run_id)
            validate_resource_id(self.tool_call_id)
            if self.owner is not None:
                validate_lease_owner(self.owner)
        except AIError as error:
            raise ValueError("tool operation identity or lease owner is invalid") from error

    def matches_admission(self, request: ToolOperationAdmission) -> bool:
        """Match a call while preserving the facts and result already admitted."""
        stored = self.arguments_payload
        supplied = request.arguments_payload
        arguments_match = (stored is None if supplied is None else
                           stored is not None and stored.digest == supplied.digest and stored.size == supplied.size)
        original = self.capability_ref
        requested = request.capability_ref
        return (
            self.execution_id == request.execution_id
            and self.tool_operation_id == request.tool_operation_id
            and self.tool_call_id == request.tool_call_id
            and self.tool_name == request.tool_name
            and self.arguments_digest == request.arguments_digest
            and arguments_match
            and self.binding_digest == request.binding_digest
            and self.agent_run_id in {request.agent_run_id, request.recovery_agent_run_id}
            and (self.status in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}
                 or (self.replay_safe is request.replay_safe and original == requested))
        )

    def to_tool_effect(self, run_id: str) -> ToolEffectRecord:
        """Expose native observations without weakening dispatch's effect proof."""
        if self.status is ToolOperationStatus.COMPLETED:
            status = "completed"
        elif self.status in {ToolOperationStatus.FAILED, ToolOperationStatus.CANCELLED}:
            status = "failed"
        else:
            # An exception observed by a native hook is not proof of effect failure.
            status = "started"
        return ToolEffectRecord(
            run_id=run_id, tool_call_id=self.tool_call_id, tool_name=self.tool_name,
            status=status,
            started_at=self.effect_started_at or self.created_at,
            ended_at=(None if status == "started" else self.effect_ended_at or self.updated_at),
            idempotency_key=self.effect_idempotency_key,
            effect_summary=self.effect_summary,
        )


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    artifact_id: str
    execution_id: str
    producer: str
    mime_type: str
    object_ref: ObjectRef
    created_at: datetime

    @property
    def size(self) -> int:
        return self.object_ref.size


@dataclass(frozen=True, slots=True)
class ApprovalRecord:
    approval_id: str
    execution_id: str
    status: ApprovalStatus
    idempotency_key: str | None = field(repr=False)
    decision: ApprovalDecision | None
    decided_by: str | None
    decision_digest: str | None
    created_at: datetime
    decided_at: datetime | None
    decision_message: str | None = None
    resolution_metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.idempotency_key is not None:
            try:
                validate_idempotency_key(self.idempotency_key)
            except AIError as error:
                raise ValueError("idempotency key is invalid") from error
        if self.decision_message is not None and not isinstance(
            self.decision_message, str
        ):
            raise ValueError("approval decision message is invalid")
        try:
            object.__setattr__(
                self,
                "resolution_metadata",
                dict(self.resolution_metadata),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("approval resolution metadata is invalid") from error


@dataclass(frozen=True, slots=True)
class ExternalCallRecord:
    call_id: str
    execution_id: str
    status: ExternalCallStatus
    idempotency_key: str | None = field(repr=False)
    created_at: datetime
    supplied_at: datetime | None
    resolution_kind: str | None = None
    result_payload: StoredPayload | None = None
    resolution_metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.idempotency_key is not None:
            try:
                validate_idempotency_key(self.idempotency_key)
            except AIError as error:
                raise ValueError("idempotency key is invalid") from error
        if self.resolution_kind not in {None, "succeeded", "retry", "failed"}:
            raise ValueError("external resolution kind is invalid")
        if self.status is ExternalCallStatus.SUPPLIED:
            if self.resolution_kind is None:
                raise ValueError("supplied external call is incomplete")
        elif self.resolution_kind is not None or self.result_payload is not None:
            raise ValueError("pending external call cannot have a resolution")
        try:
            object.__setattr__(
                self,
                "resolution_metadata",
                dict(self.resolution_metadata),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("external resolution metadata is invalid") from error


def deferred_resource_id(
    contract: str,
    tenant_id: str,
    execution_id: str,
    source_agent_run_id: str,
    tool_call_id: str,
) -> str:
    """Return the durable identity of an approval or external deferred call."""
    return canonical_sha256(
        {
            "contract": contract,
            "tenant_id": tenant_id,
            "execution_id": execution_id,
            "source_agent_run_id": source_agent_run_id,
            "tool_call_id": tool_call_id,
        }
    )




@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionStartReceipt(ExecutionStartReservationResult):
    """Confirmed admission state and the exact timeline fact inserted with it."""

    observed: Observed[ExecutionRecord]
    turn: SessionTurnRef | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionTerminalWriteReceipt(ExecutionTerminalCommitResult):
    """Execution owner state confirmed by a successful terminal CAS."""

    observed: Observed[ExecutionRecord]


@dataclass(frozen=True, slots=True)
class SessionTurnAfterImage:
    """Ephemeral transcript coordinates and bodies from a confirmed same-group write."""

    commit: SessionTurnCommit
    owner_principal_id: str
    session_revision: int
    messages: Sequence[ModelMessage] = field(repr=False)
    inline_output: StoredPayload | None = field(repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionTerminalPublication(ExecutionTerminalWriteReceipt):
    """Full publication confirmed by its owner, including any Session release."""

    session_released: bool = False
    history_seal: ExecutionHistorySealRecord | None = None
    turn_after_image: SessionTurnAfterImage | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ExecutionInsertionReceipt:
    """Transaction-local evidence of a newly inserted terminal execution."""

    transaction: StateTransaction
    execution: ExecutionRecord
    record: StoredRecord


@dataclass(frozen=True, slots=True)
class ToolBoundaryReceipt:
    """Confirmed control and effect receipts; neither grants a future dispatch."""

    execution: Observed[ExecutionRecord]
    operation: Observed[ToolOperationRecord]
    budget: BudgetUsage | None = None


class RuntimeRepository(Protocol):
    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    @property
    def state_store(self) -> StateStore: ...
    @property
    def tenant_id(self) -> str: ...
    @property
    def namespace(self) -> str: ...


class SessionRepository(SessionRepositoryContract, RuntimeRepository, Protocol):
    async def remember_repository_instruction_scopes_in_transaction(
        self,
        transaction: StateTransaction,
        session_id: str,
        *,
        tenant_id: str,
        execution_id: str,
        scopes: tuple[str, ...],
    ) -> SessionRecord: ...

    async def pending_turn_commit_in_transaction(
        self, transaction: StateTransaction, *, session_id: str, execution_id: str,
        allow_unadmitted: bool = False, allow_pending: bool = False,
    ) -> SessionTurnCommit | None: ...

    async def commit_timeline_turn_in_transaction(
        self,
        transaction: StateTransaction,
        session_id: str,
        *,
        tenant_id: str,
        execution_id: str,
        start_message_index: int,
        end_message_index: int,
        allow_unadmitted: bool = False,
        admitted_turn: SessionTurnRef | None = None,
    ) -> SessionTurnCommit | None: ...

    async def publish_and_release_turn_in_transaction(
        self,
        transaction: StateTransaction,
        session_id: str,
        *,
        tenant_id: str,
        execution_id: str,
        start_message_index: int,
        end_message_index: int,
        history_unavailable: bool,
        allow_unadmitted: bool = False,
    ) -> tuple[SessionRecord, SessionTurnCommit | None]: ...

    async def get_in_transaction(
        self,
        transaction: StateTransaction,
        session_id: str,
        *,
        tenant_id: str,
    ) -> SessionRecord: ...


class ConversationHistoryRepository(RuntimeRepository, Protocol):
    async def create(
        self, record: ConversationHistoryRecord
    ) -> ConversationHistoryRecord: ...
    async def create_in_transaction(
        self,
        transaction: StateTransaction,
        record: ConversationHistoryRecord,
    ) -> ConversationHistoryRecord: ...
    async def get(
        self,
        history_id: str,
        *,
        tenant_id: str,
    ) -> ConversationHistoryRecord | None: ...
    async def get_in_transaction(
        self,
        transaction: StateTransaction,
        history_id: str,
        *,
        tenant_id: str,
    ) -> ConversationHistoryRecord | None: ...
    async def compare_and_swap_in_transaction(
        self,
        transaction: StateTransaction,
        history_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        next_record: ConversationHistoryRecord,
    ) -> ConversationHistoryRecord: ...
    async def fork(
        self,
        source_history_id: str,
        child_history_id: str,
        *,
        session_id: str,
        tenant_id: str,
    ) -> ConversationHistoryRecord: ...
    async def get_index_node(
        self,
        node_id: str,
        *,
        tenant_id: str,
    ) -> ConversationHistoryIndexNodeRecord: ...
    async def get_forest_roots(
        self,
        head_id: str | None,
        *,
        tenant_id: str,
        max_roots: int,
    ) -> tuple[ConversationHistoryIndexNodeRecord, ...]: ...
    async def get_index_node_in_transaction(
        self,
        transaction: StateTransaction,
        node_id: str,
    ) -> ConversationHistoryIndexNodeRecord: ...
    async def get_forest_roots_in_transaction(
        self,
        transaction: StateTransaction,
        head_id: str | None,
        *,
        max_roots: int,
    ) -> tuple[ConversationHistoryIndexNodeRecord, ...]: ...


_ContentValueT = TypeVar("_ContentValueT")


class ExecutionRepository(RuntimeRepository, Protocol):
    async def read_content(
        self, capture: Callable[[StateGroupTransaction], Awaitable[_ContentValueT]],
        *, stores: Sequence[StateStore] = (),
    ) -> _ContentValueT:
        """Read owners and content together, retrying cold dependencies read-only."""
        ...

    async def get_view(
        self, execution_id: str, *, tenant_id: str,
    ) -> tuple[ResourceRef, ExecutionView] | None: ...

    async def get_attachment_input(
        self, execution_id: str, *, tenant_id: str,
    ) -> ExecutionAttachmentInput | None:
        """Read accepted input and its observation together, without terminal content."""
        ...

    async def list_child_views(
        self, execution_id: str, *, tenant_id: str,
    ) -> tuple[ExecutionView, ...]: ...

    async def get_timeline_many(
        self, execution_ids: Sequence[str], *, tenant_id: str,
    ) -> Mapping[str, ExecutionTimelineRecord]: ...

    async def create(self, record: ExecutionRecord) -> ExecutionRecord: ...
    async def create_execution(
        self, record: ExecutionRecord
    ) -> ExecutionRecord: ...
    async def create_execution_in_transaction(
        self,
        transaction: StateTransaction,
        record: ExecutionRecord,
    ) -> ExecutionRecord: ...
    async def get_header(
        self, execution_id: str, *, tenant_id: str
    ) -> ResourceRef | None: ...
    async def get(
        self, execution_id: str, *, tenant_id: str
    ) -> ExecutionRecord | None: ...
    async def get_recovery(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord | None: ...
    async def get_recovery_in_transaction(
        self, transaction: StateTransaction, execution_id: str, *, tenant_id: str,
    ) -> ExecutionRecord | None: ...
    async def get_observed(self, execution_id: str, *, tenant_id: str) -> Observed[ExecutionRecord] | None: ...
    async def get_observed_in_transaction(
        self, transaction: StateTransaction, execution_id: str, *, tenant_id: str,
    ) -> Observed[ExecutionRecord] | None: ...
    async def update_recorded_data_in_transaction(
        self, transaction: StateTransaction, execution_id: str, *, tenant_id: str,
        producer_generation: int,
        update: Callable[[Mapping[str, JsonValue] | None], Mapping[str, JsonValue]],
        observed: Observed[ExecutionRecord] | None = None,
        recovering: bool = False,
        updated_at: datetime | None = None,
    ) -> Observed[ExecutionRecord] | None: ...
    async def list_recoverable_page(
        self, *, tenant_id: str, cursor: str | None, limit: int,
    ) -> Page[ExecutionRecord]: ...
    async def compare_and_swap_in_transaction(
        self, transaction: StateTransaction, execution_id: str, *, tenant_id: str,
        expected_revision: int, next_record: ExecutionRecord,
    ) -> ExecutionRecord: ...
    async def commit_boundary_in_transaction(
        self, transaction: StateTransaction, observed: Observed[ExecutionRecord], *,
        next_record: ExecutionRecord, expected_producer_generation: int,
        expected_producer_claim_id: str, allow_cancelling: bool = False,
    ) -> Observed[ExecutionRecord]: ...
    async def get_many(
        self,
        execution_ids: Sequence[str],
        *,
        tenant_id: str,
    ) -> Mapping[str, ExecutionRecord]: ...
    async def get_in_transaction(
        self,
        transaction: StateTransaction,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> ExecutionRecord | None: ...
    async def guard_recovery_in_transaction(
        self,
        transaction: StateTransaction,
        execution: ExecutionRecord,
    ) -> None: ...
    async def record_recovery_cancel_in_transaction(
        self,
        transaction: StateTransaction,
        execution: ExecutionRecord,
        *,
        operation_id: str,
        admit_operation: Callable[[], Awaitable[OperationLedgerRecord]],
    ) -> OperationLedgerRecord: ...
    async def transition_recovery_in_transaction(
        self,
        transaction: StateTransaction,
        execution: ExecutionRecord,
        *,
        next_status: ExecutionStatus,
        event_type: ExecutionEventType,
        event_payload: Mapping[str, JsonValue],
        next_error_code: str | None,
        next_safe_error_details: Mapping[str, JsonValue],
        audit_events: Sequence[ExecutionEventAppend] = (),
        producer_generation: int | None = None,
        agent_run_seq: int | None = None,
        recovery: ExecutionRecoveryDetail | None = None,
    ) -> ExecutionRecord: ...
    async def get_start_idempotency(
        self, claim: ExecutionStartClaim
    ) -> IdempotencyRecord | None: ...
    async def compare_and_swap(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        next_record: ExecutionRecord,
    ) -> ExecutionRecord: ...
    async def list_by_session(
        self,
        session_id: str,
        *,
        tenant_id: str,
        statuses: frozenset[ExecutionStatus] | None = None,
    ) -> tuple[ExecutionRecord, ...]: ...
    async def list_children(
        self, execution_id: str, *, tenant_id: str
    ) -> tuple[ExecutionRecord, ...]: ...
    async def list_candidates(
        self,
        *,
        tenant_id: str,
        session_id: str | None,
        parent_execution_id: str | None,
        cursor: str | None,
        limit: int,
    ) -> ExecutionCandidatePage: ...
    async def claim_start(self, claim: ExecutionStartClaim) -> ExecutionRecord: ...
    async def reserve_start(
        self, reservation: ExecutionStartReservation, *,
        input_context_write: tuple[ContentArchive, PreparedArchive] | None = None,
    ) -> ExecutionStartReservationResult: ...
    async def claim_next_agent_run(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        expected_agent_run_seq: int,
        producer_claim_id: str | None = None,
    ) -> ExecutionRecord: ...
    async def claim_next_agent_run_in_transaction(
        self,
        transaction: StateTransaction,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        expected_agent_run_seq: int,
        producer_claim_id: str | None = None,
        recovery: ExecutionRecoveryDetail | None = None,
    ) -> ExecutionRecord: ...
    async def enter_deferred_wait_in_transaction(
        self,
        transaction: StateTransaction,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        expected_event_seq: int,
        expected_agent_run_seq: int,
        audit_events: Sequence[ExecutionEventAppend] = (),
        deferred_events: Sequence[ExecutionEventAppend],
        occurred_at: datetime,
        recovery: ExecutionRecoveryDetail | None = None,
    ) -> ExecutionRecord: ...
    async def claim_deferred_resume_in_transaction(
        self,
        transaction: StateTransaction,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        expected_event_seq: int,
        expected_agent_run_seq: int,
        producer_claim_id: str | None = None,
        recovery: ExecutionRecoveryDetail | None = None,
    ) -> ExecutionRecord: ...
    async def transition_task_execution(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        expected_event_seq: int,
        expected_status: ExecutionStatus,
        next_status: ExecutionStatus,
        task_attempt: int,
        task_deadline_at: datetime | None,
        task_next_attempt_at: datetime | None,
        error_code: str | None,
        safe_error_details: Mapping[str, JsonValue],
        event_type: str,
        payload: Mapping[str, JsonValue],
        occurred_at: datetime,
    ) -> ExecutionRecord: ...

    async def mark_start_unknown(
        self, commit: ExecutionStartUnknownCommit
    ) -> ExecutionRecord: ...
    async def request_cancel(
        self,
        commit: ExecutionCancelRequestCommit,
        *,
        pending_events: Sequence[ExecutionEventAppend] = (),
    ) -> ExecutionRecord: ...
    async def request_cancel_in_transaction(
        self,
        transaction: StateTransaction,
        commit: ExecutionCancelRequestCommit,
        *,
        expected_status: ExecutionStatus | None = None,
        pending_events: Sequence[ExecutionEventAppend] = (),
        recovery: ExecutionRecoveryDetail | None = None,
    ) -> ExecutionRecord: ...
    async def advance_event_seq(
        self, execution_id: str, *, tenant_id: str, expected_event_seq: int
    ) -> ExecutionRecord: ...
    async def commit_terminal(
        self,
        commit: ExecutionTerminalCommit,
        *,
        pending_events: Sequence[ExecutionEventAppend] = (),
    ) -> ExecutionTerminalCommitResult: ...
    async def get_result(
        self, execution_id: str, *, tenant_id: str
    ) -> ResultRecord | None: ...
    async def require_active_producer(
        self, execution_id: str, *, tenant_id: str, expected_producer_generation: int,
        allow_cancelling: bool = True, fresh: bool = False,
    ) -> None:
        """Check current producer control; fresh observations also refresh ordinary reads."""
        raise NotImplementedError
    async def require_revoked_producer(
        self, execution_id: str, *, tenant_id: str, producer_generation: int,
    ) -> None:
        """Prove revocation from authoritative control and any required seal in one snapshot."""
        raise NotImplementedError
    async def get_history_seal(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> ExecutionHistorySealRecord | None: ...
    async def acquire_dependency_hold(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        hold_id: str,
    ) -> bool: ...
    async def release_dependency_hold(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        hold_id: str,
    ) -> ExecutionRecord: ...
    async def close_retention(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> bool:
        """Close a source-confirmed terminal execution after dependency publication.

        The caller must verify retained Conversation publication or establish the
        never-admitted exemption from source state before calling. Terminal
        identity and admission provenance are immutable. Implementations must
        preserve the monotonic publication meaning of retention_closed and CAS
        against current dependency holds; an unknown outcome is not confirmation.
        """
        ...
    async def get_result_record(self, execution_id: str, *, tenant_id: str,
                                fresh: bool = False) -> ExecutionResultRecord | None: ...
    async def get_retention_in_transaction(self, transaction: StateTransaction, execution_id: str,
                                          *, tenant_id: str) -> ExecutionRetentionRecord | None: ...
    async def close_retention_in_transaction(
        self,
        transaction: StateTransaction,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> tuple[bool, ExecutionRetentionRecord | None]:
        """Close retention and return the same transaction's execution receipt.

        The publication requirements of close_retention also apply here. The
        returned value authorizes cleanup only after transaction confirmation.
        """
        ...
    async def require_execution_producer_in_transaction(
        self, transaction: StateTransaction, execution_id: str, *,
        expected_producer_generation: int, allow_cancelling: bool = True,
    ) -> tuple[ExecutionControlRecord | ExecutionRecord, StoredRecord]: ...
    async def require_execution_history_write_in_transaction(
        self, transaction: StateTransaction, execution_id: str,
    ) -> tuple[ExecutionControlRecord | ExecutionRecord, StoredRecord]: ...
    async def put_history_seal_in_transaction(
        self,
        transaction: StateTransaction,
        seal: ExecutionHistorySealRecord,
    ) -> ExecutionHistorySealRecord: ...


class IdempotencyRepository(RuntimeRepository, Protocol):
    async def reserve(self, record: IdempotencyRecord) -> IdempotencyRecord: ...
    async def get(
        self, scope: str, idempotency_key: str, *, tenant_id: str
    ) -> IdempotencyRecord | None: ...
    async def list_by_resource(
        self, resource_kind: ResourceKind, resource_id: str, *, tenant_id: str
    ) -> tuple[IdempotencyRecord, ...]: ...
    async def compare_and_swap(
        self,
        scope: str,
        idempotency_key: str,
        *,
        tenant_id: str,
        expected_status: IdempotencyStatus,
        next_record: IdempotencyRecord,
    ) -> IdempotencyRecord: ...


class EventRepository(RuntimeRepository, Protocol):
    async def append_many(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        events: Sequence[ExecutionEventAppend],
        expected_event_seq: int | None = None,
    ) -> tuple[ExecutionEventRecord, ...]: ...

    async def append_next(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        event_type: str,
        payload: JsonValue,
    ) -> ExecutionEventRecord: ...

    async def append_expected(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        expected_event_seq: int,
        event_type: str,
        payload: JsonValue,
    ) -> ExecutionEventRecord: ...

    async def list(
        self, execution_id: str, *, tenant_id: str, after_event_seq: int, limit: int
    ) -> Page[ExecutionEventRecord]: ...


@dataclass(frozen=True, slots=True)
class ExecutionEventAppend:
    event_type: str
    payload: Mapping[str, JsonValue] = field(repr=False)

    def __post_init__(self) -> None:
        event_type = str(self.event_type)
        if not isinstance(self.event_type, str) or not event_type:
            raise ValueError("execution event type is required")
        object.__setattr__(self, "event_type", event_type)


@dataclass(frozen=True, slots=True)
class ToolOperationAdmission:
    execution_id: str
    tool_operation_id: str
    agent_run_id: str
    recovery_agent_run_id: str | None
    tool_call_id: str
    tool_name: str
    arguments_digest: str
    binding_digest: str
    replay_safe: bool
    owner: str
    arguments_payload: StoredPayload | None = None
    producer_generation: int | None = None
    capability_ref: CapabilityRef | None = None

    def __post_init__(self) -> None:
        if self.capability_ref is not None and not isinstance(self.capability_ref, CapabilityRef):
            raise ValueError("admitted capability reference is invalid")
        if self.producer_generation is not None and (
            isinstance(self.producer_generation, bool)
            or not isinstance(self.producer_generation, int)
            or self.producer_generation < 1
        ):
            raise ValueError("tool producer generation is invalid")
        _validate_tool_arguments_payload(self.arguments_digest, self.arguments_payload)
        try:
            validate_tool_operation_id(self.tool_operation_id)
            validate_resource_id(self.execution_id)
            validate_resource_id(self.agent_run_id)
            validate_resource_id(self.tool_call_id)
            if self.recovery_agent_run_id is not None:
                validate_resource_id(self.recovery_agent_run_id)
        except AIError as error:
            raise ValueError("tool operation identity is invalid") from error


@dataclass(frozen=True, slots=True)
class ExecutionEventRecord:
    execution_id: str
    event_seq: int
    event_type: str
    payload: JsonValue = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, str) or not self.event_type:
            raise ValueError("execution event type is required")


class ApprovalRepository(RuntimeRepository, Protocol):
    async def get_header(
        self, approval_id: str, *, tenant_id: str
    ) -> ResourceRef | None: ...
    async def create(self, record: ApprovalRecord) -> ApprovalRecord: ...
    async def create_in_transaction(
        self,
        transaction: StateTransaction,
        record: ApprovalRecord,
    ) -> ApprovalRecord: ...
    async def get(
        self, approval_id: str, *, tenant_id: str
    ) -> ApprovalRecord | None: ...
    async def get_in_transaction(
        self,
        transaction: StateTransaction,
        approval_id: str,
        *,
        tenant_id: str,
    ) -> ApprovalRecord | None: ...
    async def get_approval_in_transaction(
        self,
        transaction: StateTransaction,
        approval_id: str,
        *,
        tenant_id: str,
    ) -> ApprovalRecord | None: ...
    async def decide(
        self,
        approval_id: str,
        *,
        tenant_id: str,
        expected_status: ApprovalStatus,
        idempotency_key: str,
        decision: ApprovalDecision,
        principal_id: str,
        decision_digest: str,
        decided_at: datetime,
        decision_message: str | None = None,
        resolution_metadata: Mapping[str, JsonValue] | None = None,
    ) -> ApprovalRecord: ...
    async def cancel_pending_in_transaction(
        self,
        transaction: StateTransaction,
        approval_ids: Sequence[str],
        *,
        execution_id: str,
        tenant_id: str,
        decided_at: datetime,
    ) -> tuple[ApprovalRecord, ...]: ...
    async def list_pending(
        self, execution_id: str, *, tenant_id: str
    ) -> tuple[ApprovalRecord, ...]: ...


class ExternalCallRepository(RuntimeRepository, Protocol):
    async def get_header(
        self, call_id: str, *, tenant_id: str
    ) -> ResourceRef | None: ...
    async def create_call(self, record: ExternalCallRecord) -> ExternalCallRecord: ...
    async def create_in_transaction(
        self,
        transaction: StateTransaction,
        record: ExternalCallRecord,
    ) -> ExternalCallRecord: ...
    async def get(
        self, call_id: str, *, tenant_id: str
    ) -> ExternalCallRecord | None: ...
    async def get_in_transaction(
        self,
        transaction: StateTransaction,
        call_id: str,
        *,
        tenant_id: str,
    ) -> ExternalCallRecord | None: ...
    async def supply(
        self,
        call_id: str,
        *,
        tenant_id: str,
        expected_status: ExternalCallStatus,
        idempotency_key: str,
        resolution_kind: str,
        result_payload: StoredPayload | None,
        resolution_metadata: Mapping[str, JsonValue],
        supplied_at: datetime,
    ) -> ExternalCallRecord: ...
    async def cancel_pending_in_transaction(
        self,
        transaction: StateTransaction,
        call_ids: Sequence[str],
        *,
        execution_id: str,
        tenant_id: str,
        cancelled_at: datetime,
    ) -> tuple[ExternalCallRecord, ...]: ...
    async def list_pending(
        self, execution_id: str, *, tenant_id: str
    ) -> tuple[ExternalCallRecord, ...]: ...


class OperationLedgerRepository(RuntimeRepository, Protocol):
    async def append(self, record: OperationLedgerInput) -> OperationLedgerRecord: ...

    async def append_in_transaction(
        self,
        transaction: StateTransaction,
        record: OperationLedgerInput,
    ) -> OperationLedgerRecord: ...

    async def get_in_transaction(
        self,
        transaction: StateTransaction,
        operation_id: str,
        *,
        tenant_id: str,
    ) -> OperationLedgerRecord | None: ...
    async def get(
        self, operation_id: str, *, tenant_id: str
    ) -> OperationLedgerRecord | None: ...
    async def compare_and_swap(
        self,
        operation_id: str,
        *,
        tenant_id: str,
        expected_status: OperationStatus,
        next_record: OperationLedgerRecord,
    ) -> OperationLedgerRecord: ...
    async def list_pending(
        self,
        resource_kind: ResourceKind,
        resource_id: str,
        *,
        tenant_id: str,
        limit: int,
        states: frozenset[OperationStatus] | None = None,
        after_sequence: int | None = None,
    ) -> tuple[OperationLedgerRecord, ...]: ...
    async def compact_terminal(
        self,
        resource_kind: ResourceKind,
        resource_id: str,
        *,
        tenant_id: str,
        through_sequence: int,
    ) -> None: ...


class TaskRepository(RuntimeRepository, Protocol):
    async def inspect_graph_state(
        self, graph_id: str, *, tenant_id: str
    ) -> TaskGraphInspection | None: ...

    async def get_header(
        self, graph_id: str, *, tenant_id: str
    ) -> ResourceRef | None: ...
    async def get_graph(
        self, graph_id: str, *, tenant_id: str
    ) -> TaskGraphView | None: ...
    async def graph_state(
        self, graph_id: str, *, tenant_id: str
    ) -> TaskGraphState | None: ...
    async def result_header(
        self, graph_id: str, *, tenant_id: str
    ) -> tuple[TaskGraph, int] | None: ...
    async def get_node_states(
        self,
        graph_id: str,
        node_ids: tuple[str, ...],
        *,
        tenant_id: str,
    ) -> tuple[TaskNodeView, ...]: ...
    async def get_results(
        self, graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str
    ) -> Mapping[str, TaskResultRecord]: ...
    async def get_dependency_records(
        self, graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str
    ) -> tuple[tuple[TaskNodeView, ...], Mapping[str, TaskResultRecord]]: ...
    async def get_prepared_input(
        self, graph_id: str, node_id: str, *, tenant_id: str
    ) -> TaskPreparedInputRecord | None: ...
    async def publish_prepared_input(
        self,
        lease: TaskLease,
        record: TaskPreparedInputRecord,
        *,
        tenant_id: str,
    ) -> TaskPreparedInputRecord: ...
    async def list_events(
        self, graph_id: str, *, tenant_id: str, after_event_seq: int, limit: int
    ) -> Page[TaskEvent]: ...
    async def latest_event(
        self, graph_id: str, *, tenant_id: str
    ) -> TaskEvent | None: ...
    async def scheduler_state(
        self, graph_id: str, *, tenant_id: str
    ) -> TaskGraphState: ...
    async def recover_graph(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        cancel_requested: bool = False,
        recovery_operation: OperationLedgerRecord | None = None,
        recovery_actor: Principal | None = None,
        linked_execution_ids: frozenset[str] = frozenset(),
    ) -> TaskGraphView: ...
    async def requeue_recovery(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        expected_fence: int,
        execution_id: "str | None" = None,
        next_attempt_at: "datetime | None" = None,
    ) -> TaskGraphView: ...
    async def cancel_graph(self, graph_id: str, *, tenant_id: str) -> TaskGraphView: ...
    async def claim(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        owner: str,
        lease_seconds: int,
    ) -> TaskLease: ...
    async def renew(
        self, lease: TaskLease, *, tenant_id: str, lease_seconds: int
    ) -> TaskLease: ...
    async def handoff_execution(
        self, lease: TaskLease, *, tenant_id: str, execution_id: str
    ) -> TaskNodeView: ...
    async def complete(
        self,
        lease: TaskLease | None,
        *,
        tenant_id: str,
        execution_id: str | None,
        result_digest: str,
        graph_id: str | None = None,
        node_id: str | None = None,
        expanded_nodes: tuple[TaskNode, ...] = (),
        expected_fence: int | None = None,
    ) -> TaskTerminalRecord: ...
    async def fail(
        self,
        lease: TaskLease | None,
        *,
        tenant_id: str,
        error_code: str,
        error_digest: str,
        error_origin: str = "node",
        safe_error_details: Mapping[str, JsonValue] | None = None,
        execution_id: str | None = None,
        graph_id: str | None = None,
        node_id: str | None = None,
        expected_fence: int | None = None,
    ) -> TaskTerminalRecord: ...
    async def list_nodes(
        self, graph_id: str, *, tenant_id: str
    ) -> tuple[TaskNodeView, ...]: ...


class TaskAdmissionRepository(RuntimeRepository, Protocol):
    async def admit_prepared(
        self, submission: TaskGraphSubmission
    ) -> TaskGraphView: ...

    async def get_submission_ref(
        self, graph_id: str, *, tenant_id: str,
    ) -> TaskSubmissionRef | None: ...

    async def submission_status(self, submission: TaskSubmissionRef) -> str | None: ...
    async def prepare(
        self, submission: TaskGraphSubmission
    ) -> TaskGraphSubmission: ...
    async def prepare_with_disposition(
        self, submission: TaskGraphSubmission
    ) -> tuple[TaskGraphSubmission, bool]:
        """Return true only for this caller's confirmed absent-to-prepared commit."""
        ...
    async def cancel_submission(
        self, submission: TaskSubmissionRef, operation: OperationLedgerInput
    ) -> bool: ...

    async def admit(
        self, admission: TaskGraphAdmission, graph: TaskGraph
    ) -> TaskGraphView: ...
    async def get(
        self, graph_id: str, *, tenant_id: str
    ) -> TaskGraphAdmission | None: ...
    async def list_recoverable_page(
        self, *, cursor: str | None, limit: int
    ) -> Page[TaskGraphLaunch]: ...


class EvaluationRepository(RuntimeRepository, Protocol):
    async def publish_dataset(self, dataset: DatasetContract, cases: tuple[CaseContract, ...],
                              *, idempotency: IdempotencyRecord, owner_principal_id: str, content_expires_at: datetime | None = None) -> DatasetRef: ...
    async def get_dataset(self, ref: DatasetRef) -> DatasetContract | None: ...
    async def dataset_owner(self, ref: DatasetRef) -> str | None: ...
    async def dataset_expiry(self, ref: DatasetRef) -> datetime | None: ...
    async def case_owner(self, ref: CaseRef) -> str | None: ...
    async def get_case(self, ref: CaseRef) -> CaseContract | None: ...
    async def get_cases(self, refs: tuple[CaseRef, ...]) -> tuple[CaseContract, ...]: ...
    async def reserve_experiment(self, record: EvaluationRecord) -> EvaluationRecord: ...
    async def get(self, experiment_id: str, *, tenant_id: str) -> EvaluationRecord | None: ...
    async def update(self, experiment_id: str, change: Callable[[EvaluationRecord], EvaluationRecord]) -> EvaluationRecord: ...
    async def register_launch_intent(self, experiment_id: str, intent: EvaluationLaunchIntent,
                                     *, capacity: int) -> EvaluationRecord: ...
    async def append_slot_disposition(self, experiment_id: str, item: EvaluationSlotDisposition) -> EvaluationRecord: ...
    async def close_reservation_gate(self, experiment_id: str, *, budget: bool = False) -> EvaluationRecord: ...
    async def settle_intent(self, experiment_id: str, slot_id: str,
                            *, confirmed: bool, released: bool) -> EvaluationRecord: ...
    async def publish_trial_evidence(self, experiment_id: str, evidence: EvaluationTrialEvidence) -> EvaluationRecord: ...
    async def publish_evidence(self, evidence: EvidenceBundle) -> EvidenceBundle: ...
    async def read_evidence(self, ref: EvidenceRef) -> EvidenceBundle | None: ...
    async def publish_report(self, report: EvaluationReport | ComparisonReport) -> EvaluationReport | ComparisonReport: ...
    async def purge_expired_datasets(self, *, now: datetime, owner_principal_id: str, limit: int) -> tuple[DatasetRef, ...]: ...
    async def list_expired(self, *, now: datetime, limit: int, owner_principal_id: str | None = None) -> tuple[EvaluationRecord, ...]: ...
    async def purge(self, experiment_id: str, *, now: datetime, objects: tuple[tuple[PersistenceDomain, ObjectRef], ...] = (),
                    capture_keys: tuple[str, ...] = ()) -> tuple[tuple[PersistenceDomain, ObjectRef], ...]: ...
    async def pending_cleanup(self, *, owner_principal_id: str, limit: int | None) -> tuple[EvaluationCleanupRecord, ...]: ...
    async def acknowledge_cleanup(self, experiment_id: str, objects: tuple[tuple[PersistenceDomain, ObjectRef], ...] = (),
                                  *, capture_keys: tuple[str, ...] = ()) -> None: ...
    async def get_report_at(self, cutoff: EvaluationReadCutoff) -> EvaluationReport | None: ...
    async def get_report(self, report_id: str) -> EvaluationReport | ComparisonReport | None: ...


class MemoryRepository(RuntimeRepository, Protocol):
    async def capture_scope(
        self, *, tenant_id: str, memory_scope: str,
        transient_execution_id: str | None = None,
    ) -> tuple[MemoryRecord, ...]: ...
    async def get_header(
        self, memory_id: str, *, tenant_id: str
    ) -> ResourceRef | None: ...
    async def apply_write(
        self,
        record: MemoryRecord,
        *,
        expected_revision: int | None,
        operation: OperationLedgerInput,
    ) -> tuple[MemoryRecord | None, bool]: ...
    async def get(self, memory_id: str, *, tenant_id: str) -> MemoryRecord | None: ...
    async def list(
        self,
        *,
        tenant_id: str,
        memory_scope: str,
        transient_execution_id: str | None = None,
        prefix: str,
        cursor: str | None,
        limit: int,
    ) -> Page[MemoryRecord]: ...
    async def apply_delete(
        self,
        memory_id: str,
        *,
        tenant_id: str,
        expected_revision: int | None,
        operation: OperationLedgerInput,
    ) -> tuple[bool, bool]: ...


class ArtifactRepository(RuntimeRepository, Protocol):
    async def put_metadata(self, record: ArtifactRecord) -> ArtifactRecord: ...
    async def get_header(
        self, artifact_id: str, *, tenant_id: str
    ) -> ResourceRef | None: ...
    async def get_metadata(
        self, artifact_id: str, *, tenant_id: str
    ) -> ArtifactRecord | None: ...
    async def list_by_execution(
        self, execution_id: str, *, tenant_id: str, cursor: str | None, limit: int
    ) -> Page[ArtifactRecord]: ...


@dataclass(frozen=True, slots=True)
class ConversationRepositories:
    sessions: SessionRepository | None
    histories: ConversationHistoryRepository
    operations: OperationLedgerRepository


BudgetAdmissionT = TypeVar("BudgetAdmissionT")


class BudgetRepository(Protocol):
    @property
    def state_store(self) -> StateStore: ...
    async def retry_admission(
        self, operation: Callable[[], Awaitable[BudgetAdmissionT]],
    ) -> BudgetAdmissionT: ...
    async def close(self) -> None: ...
    async def ensure(self, scope_id: str, limits: RunBudget) -> BudgetUsage: ...
    async def ensure_in_transaction(
        self, transaction: StateTransaction, scope_id: str, limits: RunBudget,
    ) -> BudgetUsage: ...
    async def read(self, scope_id: str) -> BudgetUsage: ...
    async def read_in_transaction(
        self, transaction: StateTransaction, scope_id: str,
    ) -> BudgetUsage: ...
    async def check(self, scope_id: str) -> BudgetUsage: ...
    async def admit_model(
        self, scope_id: str, request_id: str, *,
        turn_authority: tuple[StateStore, Callable[[StateTransaction], Awaitable[None]]] | None = None,
    ) -> BudgetUsage: ...
    async def settle_model(
        self, scope_id: str, request_id: str, total_tokens: int | None,
    ) -> BudgetUsage: ...
    async def admit_tool(
        self, scope_id: str, call_id: str, *,
        turn_authority: tuple[StateStore, Callable[[StateTransaction], Awaitable[None]]] | None = None,
    ) -> BudgetUsage: ...
    async def admit_tool_in_transaction(
        self, transaction: StateTransaction, scope_id: str, call_id: str, *, admission_id: str,
    ) -> BudgetUsage: ...
    async def read_tool_admission(
        self, scope_id: str, call_id: str, *, admission_id: str,
    ) -> BudgetUsage | None: ...


@dataclass(frozen=True, slots=True)
class ExecutionRepositories:
    executions: ExecutionRepository
    events: EventRepository
    idempotency: IdempotencyRepository
    operations: OperationLedgerRepository
    budgets: BudgetRepository


@dataclass(frozen=True, slots=True)
class MemoryRepositories:
    records: MemoryRepository
    operations: OperationLedgerRepository


@dataclass(frozen=True, slots=True)
class ArtifactRepositories:
    records: ArtifactRepository
    operations: OperationLedgerRepository


@dataclass(frozen=True, slots=True)
class TaskRepositories:
    tasks: TaskRepository
    operations: OperationLedgerRepository
    admissions: TaskAdmissionRepository


@dataclass(frozen=True, slots=True)
class EvaluationRepositories:
    records: EvaluationRepository
    idempotency: IdempotencyRepository
    operations: OperationLedgerRepository


@dataclass(frozen=True, slots=True)
class CheckpointRepositories:
    """Control records paired with Checkpoint's run-context archive."""

    approvals: ApprovalRepository
    external_calls: ExternalCallRepository
    operations: OperationLedgerRepository
    tools: ToolStateRepository


from ._evaluation_records import EvaluationHumanDecision

__all__ = ["ExecutionAttachmentInput", "ExecutionObservationRecord", "ToolOperationMetadata", 'ExecutionMembershipRecord', 'ExecutionStartReceipt', 'ExecutionTerminalPublication', 'ToolBoundaryReceipt', 'ExecutionInsertionReceipt', 'AgentAttemptClaim', 'ApprovalRecord', 'ApprovalRepository', 'ArchivedContextBlock', 'ArtifactRecord', 'ArtifactRepositories', 'ArtifactRepository', 'BudgetRepository', 'ContextProjection', 'ConversationCursor', 'ConversationHistoryRecord', 'ConversationHistoryRepository', 'ConversationRepositories', 'EvaluationHumanDecision', 'EvaluationLaunchIntent', 'EvaluationRecord', 'EvaluationRepositories', 'EvaluationRepository', 'EvaluationSlotDisposition', 'EvaluationTrialEvidence', 'EventRepository', 'ExecutionCancelRequestCommit', 'ExecutionEventAppend', 'ExecutionEventRecord', 'ExecutionHistorySealRecord', 'ExecutionRecord', 'ExecutionRepositories', 'ExecutionRepository', 'ExecutionRunSealHead', 'ExecutionStartClaim', 'ExecutionStartReservation', 'ExecutionStartReservationResult', 'ExecutionStartUnknownCommit', 'ExecutionTerminalCommit', 'ExecutionTerminalCommitResult', 'ExternalCallRecord', 'ExternalCallRepository', 'HistoryQuality', 'IdempotencyRecord', 'IdempotencyRepository', 'IdempotencyTerminalUpdate', 'InlineContextBlock', 'LoadedContextMessage', 'LoadedModelContext', 'MemoryRecord', 'MemoryRepositories', 'MemoryRepository', 'ModelClientBodyRef', 'ModelClientRequestRef', 'ModelClientResponseRef', 'ModelInteractionRecord', 'OperationLedgerRepository', 'OperationTerminalUpdate', 'PendingDeferredCall', 'PendingToolContinuation', 'ExecutionRecoveryDetail', 'ExecutionRecoveryState', 'RecoveryConversationIntent', 'RecoveryHandoffPhase', 'CheckpointRepositories', 'RecoveryTerminalHandoff', 'RecoveryTerminalOutcome', 'ResultRecord', 'RuntimePayloadRef', 'RuntimeRepository', 'SessionRecord', 'SessionRepository', 'StoredAgentRunCheckpoint', 'StreamAttemptRecord', 'TaskAdmissionRepository', 'TaskPreparedInputRecord', 'TaskRepositories', 'TaskRepository', 'ToolOperationAdmission', 'ToolOperationRecord', 'ToolStateRepository', 'TranscriptChunk', 'TranscriptHeadRecord', 'TranscriptMessageRef', 'TranscriptOrigin', 'TranscriptOwnerDomain', 'TranscriptSeekDimension', 'TranscriptSeekRecord', 'TranscriptSpanRef', 'decode_tool_operation_failure', 'decode_tool_operation_failure_receipt', 'deferred_resource_id']


@runtime_checkable
class ToolStateRepository(RuntimeRepository, Protocol):
    async def settle_deferred_result(
        self, expected: ToolOperationRecord, *,
        result_payload: StoredPayload | None, error_code: str | None, error_payload: StoredPayload | None,
    ) -> ToolOperationRecord: ...

    async def record_tool_effect(
        self, effect: ToolEffectRecord, *, execution_id: str,
        tool_operation_id: str, binding_digest: str,
        recovery_agent_run_id: str | None = None,
        observed: Observed[ToolOperationRecord] | None = None,
    ) -> "Observed[ToolOperationRecord]": ...

    async def observe_operation(
        self, tool_operation_id: str, *, tenant_id: str,
    ) -> "Observed[ToolOperationRecord] | None": ...

    async def admit(self, request: ToolOperationAdmission) -> ToolOperationRecord: ...
    async def reserve(self, record: ToolOperationRecord) -> ToolOperationRecord: ...
    async def get_operation(
        self, tool_operation_id: str, *, tenant_id: str
    ) -> "ToolOperationRecord | None": ...
    async def list_by_execution(
        self, execution_id: str, *, tenant_id: str
    ) -> tuple[ToolOperationRecord, ...]: ...
    async def get_operations(
        self, operation_ids: Sequence[str], *, tenant_id: str,
    ) -> tuple[ToolOperationRecord, ...]: ...
    async def list_by_agent_run(
        self, agent_run_id: str, *, tenant_id: str,
        execution_id: str | None = None, recovery_agent_run_id: str | None = None,
    ) -> tuple[ToolOperationRecord, ...]: ...
    async def fail_payload(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
        error_code: str,
        error_payload: StoredPayload,
    ) -> ToolOperationRecord: ...
    async def mark_effect_unknown(
        self, tool_operation_id: str, *, tenant_id: str, owner: str, fence: int,
        error_code: str | None,
        write: Callable[[StateTransaction], Awaitable[None]] | None = None,
    ) -> ToolOperationRecord: ...
    async def defer(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
    ) -> ToolOperationRecord: ...
    async def has_by_agent_run(self, agent_run_id: str, *, tenant_id: str) -> bool: ...
