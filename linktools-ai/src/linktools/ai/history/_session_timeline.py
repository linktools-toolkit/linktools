#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Session timeline capture, coordinated refresh, and read-only projection."""

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal, Protocol, cast

from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)

from ..core import (
    AuthorizationAction,
    AuthorizationPolicy,
    CursorSigner,
    ExecutionStatus,
    JsonValue,
    normalize_json_value,
    Page,
    Principal,
    ResourceKind,
    ResourceRef,
    SessionStatus,
    canonical_sha256,
    validate_page_limit,
)
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload
from ..core import decode_cursor as decode_runtime_cursor
from ..core import encode_cursor as encode_runtime_cursor
from ..inputs import stored_user_input_view
from ..model.messages import (
    THINKING_ELAPSED_MS_METADATA_KEY, TOOL_ARGUMENT_PREVIEWS_METADATA_KEY, TOOL_ELAPSED_MS_METADATA_KEY,
    tool_error_message,
)
from ..session import SessionTurn, SessionTurnItem
from ..persistence.contracts import (
    ConversationRepositories,
    ConversationHistoryRecord,
    ConversationHistoryRepository,
    ExecutionRepository,
    TranscriptHeadRecord,
)
from ..execution import ExecutionRecord, ExecutionTimelineRecord, StoredUserInput
from ..session import SessionRecord, SessionTurnCommit, SessionTurnRef, ToolProcessItem, ToolProcessStatus
from ..persistence.runs import ConversationPersistence
from ..persistence.repositories import ConversationHistoryRepositoryImpl, SessionRepositoryImpl
from ..persistence.repositories import ExecutionRepositoryImpl
from ..persistence.runs import ModelInteractionStateStepArchive
from ..persistence.runs import StateStepArchive
from ..persistence.state import GroupRecordReader, StateGroupTransaction
from ..persistence.runs import project_session_history_message

_TIMELINE_PROJECTION_VERSION = 1
_TIMELINE_CURSOR_KIND = "SESSION_TIMELINE"


class SessionTimelineTranscriptStore(Protocol):
    async def committed_conversation_message_count(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
    ) -> int: ...

    async def read_conversation_payload(self, payload: StoredPayload) -> bytes: ...

    async def read_execution_payload(self, payload: StoredPayload) -> bytes: ...

    def iter_conversation_message_range(
        self,
        *,
        history_id: str | None,
        agent_run_id: str,
        tenant_id: str,
        start: int,
        end: int,
    ) -> AsyncIterator[object]: ...


def _timeline_items(messages: tuple[ModelMessage, ...]) -> tuple[SessionTurnItem, ...]:
    values: list[SessionTurnItem] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            kinds, durations = {"tool_result"}, None
        elif isinstance(message, ModelResponse):
            kinds = {"assistant", "thinking", "tool_call"}
            durations = (message.metadata or {}).get(THINKING_ELAPSED_MS_METADATA_KEY)
        else:
            continue
        # ModelResponse history projection emits one item per part, in part order.
        for part_index, item in enumerate(project_session_history_message(message)):
            if item.item_kind not in kinds:
                continue
            elapsed = durations.get(str(part_index)) if item.item_kind == "thinking" and isinstance(durations, Mapping) else None
            values.append(
                SessionTurnItem(
                    len(values) + 1,
                    item.item_kind,
                    item.content,
                    item.tool_name,
                    item.tool_call_id,
                    elapsed if type(elapsed) is int and elapsed >= 0 else None,
                )
            )
    return tuple(values)


def _timeline_filter_digest(session_id: str) -> str:
    return canonical_sha256(
        {
            "session_id": session_id,
            "projection_version": _TIMELINE_PROJECTION_VERSION,
        }
    )


def _timeline_cursor(
    *,
    tenant_id: str,
    session_id: str,
    source_session_id: str,
    before_turn_seq: int,
    signer: CursorSigner,
) -> str:
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind=_TIMELINE_CURSOR_KIND,
        filter_digest=_timeline_filter_digest(session_id),
        position=json.dumps(
            [source_session_id, before_turn_seq],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def _decode_timeline_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    session_id: str,
    signer: CursorSigner,
) -> "tuple[str, int] | None":
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind=_TIMELINE_CURSOR_KIND,
        filter_digest=_timeline_filter_digest(session_id),
    )
    try:
        coordinate = json.loads(payload.position)
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if (
        payload.revision != 0
        or not isinstance(coordinate, list)
        or len(coordinate) != 2
        or not isinstance(coordinate[0], str)
        or not coordinate[0]
        or isinstance(coordinate[1], bool)
        or not isinstance(coordinate[1], int)
        or coordinate[1] < 1
    ):
        raise AIError(ErrorCode.CURSOR_INVALID)
    return coordinate[0], coordinate[1]


async def _timeline_blocks(
    conversation: ConversationRepositories,
    root: SessionRecord,
    *,
    coordinate: "tuple[str, int] | None",
    limit: int,
    pending_execution: ExecutionRecord | None = None,
) -> tuple[
    tuple[tuple[SessionRecord, tuple[SessionTurnRef, ...]], ...],
    "tuple[str, int] | None",
]:
    tenant_id = conversation.sessions.tenant_id
    source_id = root.session_id if coordinate is None else coordinate[0]
    source_before = None if coordinate is None else coordinate[1]
    remaining = limit
    newest_first: list[tuple[SessionRecord, tuple[SessionTurnRef, ...]]] = []
    visited: set[str] = set()
    current: SessionRecord | None = root if source_id == root.session_id else None
    while remaining > 0:
        if source_id in visited:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_timeline_blocks", "reason": "session_lineage_cycle"},
            )
        visited.add(source_id)
        if current is None or current.session_id != source_id:
            current = await conversation.sessions.get(source_id, tenant_id=tenant_id)
            if current is None:
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
            if current.owner_principal_id != root.owner_principal_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "session_timeline_timeline_blocks", "reason": "session_lineage_owner_mismatch"},
                )
        pending = pending_execution if coordinate is None and source_id == root.session_id else None
        head = await conversation.sessions.timeline_head(source_id, tenant_id=tenant_id)
        display_head = head + (pending is not None)
        before = display_head + 1 if source_before is None else source_before
        if before < 1 or before > display_head + 1:
            raise AIError(ErrorCode.CURSOR_INVALID)
        available = before - 1
        if available:
            count = min(remaining, available)
            start = before - count
            values = await conversation.sessions.list_timeline_turns(
                source_id,
                tenant_id=tenant_id,
                start_turn_seq=min(start, head) if pending is not None and head else start,
                end_turn_seq=min(before, head + 1),
            )
            if pending is not None:
                # An observation cannot replace a missing canonical execution
                # behind an existing turn, including a pending-only page.
                if any(value.execution_id == pending.execution_id for value in values):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "session_timeline_timeline_blocks", "reason": "duplicate_pending_turn_in_block"},
                    )
                values = tuple(value for value in values if value.turn_seq >= start)
                values += (SessionTurnRef(source_id, head + 1, pending.execution_id),)
            newest_first.append((current, values))
            remaining -= len(values)
            before = start
        source_before = before
        if remaining == 0:
            break
        if before > 1:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_timeline_blocks", "reason": "historical_block_has_pending_turn"},
            )
        parent = current.timeline_parent_session_id
        if parent is None:
            source_id = ""
            break
        source_id = parent
        source_before = current.timeline_parent_turn_seq + 1
        current = None

    next_coordinate: tuple[str, int] | None = None
    if source_id:
        if current is None or current.session_id != source_id:
            current = await conversation.sessions.get(source_id, tenant_id=tenant_id)
            if current is None:
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        before = 1 if source_before is None else source_before
        if before > 1 or current.timeline_parent_session_id is not None:
            next_coordinate = (source_id, before)
    return tuple(reversed(newest_first)), next_coordinate


_TimelineBlocks = tuple[tuple[SessionRecord, tuple[SessionTurnRef, ...]], ...]


@dataclass(frozen=True, slots=True)
class SessionTimelineCapture:
    root: SessionRecord
    blocks: _TimelineBlocks
    next_coordinate: tuple[str, int] | None
    executions: Mapping[str, ExecutionTimelineRecord | ExecutionRecord]
    commits: dict[tuple[str, int], SessionTurnCommit]
    pending_execution: ExecutionRecord | None = None
    histories: Mapping[str, tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord]] = field(default_factory=dict)



def _timeline_history_capture_repository(
    conversation: ConversationRepositories,
    transcript_store: SessionTimelineTranscriptStore | None,
) -> ConversationHistoryRepositoryImpl | None:
    """Select only the existing same-owner transcript capture route."""
    histories = conversation.histories
    session_store = conversation.sessions.state_store
    if (type(histories) is ConversationHistoryRepositoryImpl
            and histories.state_store is session_store
            and type(transcript_store) is ConversationPersistence
            and type(transcript_store.archive) in (StateStepArchive, ModelInteractionStateStepArchive)
            and transcript_store.archive.state_store is session_store
            and transcript_store.archive.transcript_repository.accepts_history_capture(histories)):
        return histories
    return None


class _ActiveSessionAdmission(Exception):
    def __init__(self, record: SessionRecord) -> None:
        self.record = record


async def capture_session_timeline(
    conversation: ConversationRepositories,
    executions: ExecutionRepository,
    session_id: str,
    *,
    tenant_id: str,
    cursor: str | None,
    cursor_signer: CursorSigner,
    limit: int,
    pending_execution: ExecutionRecord | None = None,
    authorized_header: ResourceRef | None = None,
    refresh_phase: Literal["initial", "final"] | None = None,
    include_active: bool = False,
    transcript_store: SessionTimelineTranscriptStore | None = None,
    validate_active: Callable[[SessionRecord, ExecutionRecord | ExecutionTimelineRecord | None], ExecutionRecord | ExecutionTimelineRecord | None] | None = None,
) -> SessionTimelineCapture:
    shared_native_scope = (
        type(conversation.sessions) is SessionRepositoryImpl
        and type(executions) is ExecutionRepositoryImpl
        and conversation.sessions.state_store.storage_group
        is executions.state_store.storage_group
    )

    admitted_records: dict[str, ExecutionRecord | ExecutionTimelineRecord] = {}

    async def read_blocks() -> tuple[SessionRecord, _TimelineBlocks, tuple[str, int] | None]:
        nonlocal pending_execution
        root = await conversation.sessions.get(session_id, tenant_id=tenant_id)
        if root is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        if authorized_header is not None and (
                authorized_header.kind is not ResourceKind.SESSION
                or authorized_header.tenant_id != tenant_id
                or root.session_id != authorized_header.id
                or root.owner_principal_id != authorized_header.owner_principal_id):
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        if refresh_phase == "initial" and root.active_execution_id is not None:
            if not shared_native_scope or validate_active is None:
                raise _ActiveSessionAdmission(root)
            # Admission cleanup precedes page validation and history access.
            # Reuse the live record within this same metadata snapshot.
            active_records = await executions.get_timeline_many(
                (root.active_execution_id,), tenant_id=tenant_id,
            )
            active = validate_active(root, active_records.get(root.active_execution_id))
            if active is None:
                raise _ActiveSessionAdmission(root)
            admitted_records[active.execution_id] = active
        if refresh_phase is not None and transcript_store is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if pending_execution is not None:
            # The observation is never admission: canonical state in this same
            # snapshot wins if the owner committed or promoted during capture.
            if (root.status is not SessionStatus.OPEN
                    or root.active_execution_id is not None
                    or pending_execution.session_id != root.session_id
                    or pending_execution.parent_execution_id is not None
                    or pending_execution.created_at < root.created_at):
                pending_execution = None
            else:
                execution_id = pending_execution.execution_id
                # A source miss is the normal case for a cache-only pending
                # turn. No payload or native message is needed to prove it.
                if (not shared_native_scope or await executions.get_header(execution_id, tenant_id=tenant_id) is not None):
                    if execution_id in await executions.get_timeline_many((execution_id,), tenant_id=tenant_id):
                        pending_execution = None
        page_limit = validate_page_limit(limit)
        coordinate = _decode_timeline_cursor(
            cursor, tenant_id=tenant_id, session_id=session_id, signer=cursor_signer,
        )
        blocks, next_coordinate = await _timeline_blocks(
            conversation, root, coordinate=coordinate, limit=page_limit,
            pending_execution=pending_execution,
        )
        return root, blocks, next_coordinate

    async def execution_records(
        root: SessionRecord, blocks: _TimelineBlocks,
        commits: Mapping[tuple[str, int], SessionTurnCommit],
    ) -> Mapping[str, ExecutionTimelineRecord | ExecutionRecord]:
        ids = tuple(
            ref.execution_id for _record, refs in blocks for ref in refs
        )
        if (include_active or refresh_phase is not None) and root.active_execution_id is not None:
            ids += (root.active_execution_id,)
        ids = tuple(dict.fromkeys(ids))
        # Only the synthetic newest turn may omit canonical membership.
        # A continuation consists entirely of persisted references.
        pending = {} if pending_execution is None or cursor is not None else {pending_execution.execution_id: pending_execution}
        ids = tuple(value for value in ids if value not in pending and value not in admitted_records)
        records = await executions.get_timeline_many(ids, tenant_id=tenant_id) if ids else {}
        if len(records) != len(ids):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_execution_records", "reason": "execution_batch_incomplete"},
            )
        combined = {**pending, **admitted_records, **records}
        # The session policy authorizes readers; the admitted actor need not own
        # the session. Durable membership is established by session and turn IDs.
        for source, refs in blocks:
            for ref in refs:
                execution = combined[ref.execution_id]
                commit = commits.get((ref.session_id, ref.turn_seq))
                if (execution.session_id != source.session_id or execution.parent_execution_id is not None
                        or commit is not None and execution.completed_at is None):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "session_timeline_execution_records", "reason": "timeline_execution_identity_or_state_mismatch"},
                    )
        return combined

    async def commit_records(
        blocks: _TimelineBlocks,
    ) -> dict[tuple[str, int], SessionTurnCommit]:
        commits: dict[tuple[str, int], SessionTurnCommit] = {}
        for record, refs in blocks:
            if not refs:
                continue
            values = await conversation.sessions.list_timeline_commits(
                record.session_id, tenant_id=conversation.sessions.tenant_id,
                start_turn_seq=refs[0].turn_seq,
                end_turn_seq=refs[-1].turn_seq + 1,
            )
            admitted = {ref.turn_seq: ref.execution_id for ref in refs}
            for value in values:
                key = record.session_id, value.turn_seq
                if (value.session_id != record.session_id
                        or admitted.get(value.turn_seq) != value.execution_id
                        or key in commits):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "session_timeline_commit_records", "reason": "timeline_commit_identity_or_sequence_mismatch"},
                    )
                commits[key] = value
        return commits

    # Custom owners may schedule child tasks or perform their own I/O boundaries.
    if (type(conversation.sessions) is not SessionRepositoryImpl
            or type(executions) is not ExecutionRepositoryImpl):
        root, blocks, next_coordinate = await read_blocks()
        commits = await commit_records(blocks)
        records = await execution_records(root, blocks, commits)
        return SessionTimelineCapture(root, blocks, next_coordinate, records, commits, pending_execution)

    session_store = conversation.sessions.state_store
    execution_store = executions.state_store
    if session_store.storage_group is execution_store.storage_group:
        initial_pending = pending_execution
        async def read(_group: StateGroupTransaction) -> SessionTimelineCapture:
            nonlocal pending_execution
            pending_execution = initial_pending
            admitted_records.clear()
            root, blocks, next_coordinate = await read_blocks()
            histories = _timeline_history_capture_repository(conversation, transcript_store)
            capture_histories = histories is not None
            transaction = _group.transaction(session_store)
            if capture_histories:
                keys: list[bytes] = []
                for record, refs in blocks:
                    if not refs:
                        continue
                    keys.extend(conversation.sessions.timeline_commit_record_keys(
                        record.session_id, start_turn_seq=refs[0].turn_seq,
                        end_turn_seq=refs[-1].turn_seq + 1,
                    ))
                    if record.history_id is not None and record.continuation is not None:
                        keys.extend(histories.history_record_keys(record.history_id))
                if keys:
                    execution_ids = tuple(ref.execution_id for _record, refs in blocks for ref in refs)
                    if (include_active or refresh_phase is not None) and root.active_execution_id is not None:
                        execution_ids += (root.active_execution_id,)
                    if isinstance(_group, GroupRecordReader):
                        requests = {session_store: tuple(dict.fromkeys(keys))}
                        requests[execution_store] = tuple(dict.fromkeys((*requests.get(execution_store, ()), *(
                            executions.execution_record_key(identity) for identity in execution_ids
                            if identity not in admitted_records
                        ))))
                        if isinstance(executions, ExecutionRepositoryImpl):
                            await executions.prefetch_timeline_records(
                                tuple(identity for identity in execution_ids if identity not in admitted_records),
                                additional_records={session_store: tuple(dict.fromkeys(keys))})
                        await _group.get_records(requests)
                    else:
                        await transaction.get_records(tuple(dict.fromkeys(keys)))
            commits = await commit_records(blocks)
            records = await execution_records(root, blocks, commits)
            history_captures: dict[str, tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord]] = {}
            if capture_histories:
                for record, refs in blocks:
                    if (record.history_id is None or record.continuation is None
                            or not any(
                                (commit := commits.get((record.session_id, ref.turn_seq))) is not None
                                and commit.end_message_index > commit.start_message_index
                                for ref in refs
                            )):
                        continue
                    captured = await histories.get_with_head_in_transaction(
                        transaction, record.history_id, tenant_id=histories.tenant_id,
                    )
                    if captured is None:
                        raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
                    history_captures[record.history_id] = histories, *captured
            return SessionTimelineCapture(
                root, blocks, next_coordinate, records, commits, pending_execution, history_captures,
            )

        return await executions.read_content(read, stores=(session_store,))

    # Separate routes keep their own snapshots; no cross-database scope is implied.
    async def read_conversation(_transaction: object):
        root, blocks, next_coordinate = await read_blocks()
        commits = await commit_records(blocks)
        return root, blocks, next_coordinate, commits

    root, blocks, next_coordinate, commits = await session_store.read(read_conversation)
    records = await execution_records(root, blocks, commits)
    return SessionTimelineCapture(root, blocks, next_coordinate, records, commits, pending_execution)


async def capture_session_refresh(
    conversation: ConversationRepositories,
    executions: ExecutionRepository,
    session_id: str,
    *,
    tenant_id: str,
    cursor: str | None,
    cursor_signer: CursorSigner,
    limit: int,
    reconcile: Callable[[SessionRecord], Awaitable[SessionRecord]],
    transcript_store: SessionTimelineTranscriptStore | None,
    validate_active: Callable[[SessionRecord, ExecutionRecord | ExecutionTimelineRecord | None], ExecutionRecord | ExecutionTimelineRecord | None],
    pending_execution: ExecutionRecord | None = None,
    authorized_header: ResourceRef | None = None,
) -> SessionTimelineCapture:
    """Capture authorized metadata, reconciling terminal admission outside read scopes."""
    try:
        return await capture_session_timeline(
            conversation, executions, session_id, tenant_id=tenant_id,
            cursor=cursor, cursor_signer=cursor_signer, limit=limit,
            pending_execution=pending_execution, authorized_header=authorized_header,
            refresh_phase="initial", transcript_store=transcript_store,
            validate_active=validate_active,
        )
    except _ActiveSessionAdmission as admission:
        await reconcile(admission.record)
    return await capture_session_timeline(
        conversation, executions, session_id, tenant_id=tenant_id,
        cursor=cursor, cursor_signer=cursor_signer, limit=limit,
        pending_execution=pending_execution, authorized_header=authorized_header,
        refresh_phase="final", transcript_store=transcript_store,
    )


async def project_session_timeline(
    conversation: ConversationRepositories,
    executions: ExecutionRepository,
    authorization: AuthorizationPolicy,
    cursor_signer: CursorSigner,
    transcript_store: SessionTimelineTranscriptStore,
    session_id: str,
    *,
    principal: Principal,
    cursor: "str | None" = None,
    limit: int = 100,
    pending_session_execution: Callable[[ResourceRef], Awaitable[ExecutionRecord | None]] | None = None,
) -> Page[SessionTurn]:
    limit = validate_page_limit(limit)
    header = await conversation.sessions.get_header(
        session_id,
        tenant_id=principal.tenant_id,
    )
    if header is None:
        raise AIError(ErrorCode.AUTHORIZATION_DENIED)
    await authorization.authorize(principal, AuthorizationAction.SESSION_READ, header)
    pending = None if pending_session_execution is None else await pending_session_execution(header)
    state = await capture_session_timeline(
        conversation, executions, session_id,
        tenant_id=principal.tenant_id, cursor=cursor, cursor_signer=cursor_signer,
        limit=limit, pending_execution=pending,
        authorized_header=header,
        transcript_store=transcript_store,
    )
    return await project_captured_session_timeline(
        state, transcript_store, cursor_signer, session_id=session_id,
        tenant_id=principal.tenant_id, transcript_tenant_id=conversation.sessions.tenant_id,
    )


async def project_session_turn(
    conversation: ConversationRepositories,
    executions: ExecutionRepository,
    authorization: AuthorizationPolicy,
    cursor_signer: CursorSigner,
    transcript_store: SessionTimelineTranscriptStore,
    session_id: str,
    execution_id: str,
    *,
    principal: Principal,
) -> SessionTurn:
    """Read one committed local-session turn without scanning timeline pages.

    This bounded read requires the built-in repositories in one storage group.
    It does not synthesize pending turns or resolve inherited session history.
    """
    sessions = conversation.sessions
    if (type(sessions) is not SessionRepositoryImpl
            or type(executions) is not ExecutionRepositoryImpl
            or sessions.state_store.storage_group is not executions.state_store.storage_group):
        raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
    header = await sessions.get_header(session_id, tenant_id=principal.tenant_id)
    if header is None:
        raise AIError(ErrorCode.AUTHORIZATION_DENIED)
    await authorization.authorize(principal, AuthorizationAction.SESSION_READ, header)

    async def capture(group: StateGroupTransaction) -> SessionTimelineCapture:
        root = await sessions.get(session_id, tenant_id=principal.tenant_id)
        if (root is None or root.session_id != header.id
                or root.owner_principal_id != header.owner_principal_id):
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        histories = _timeline_history_capture_repository(conversation, transcript_store)
        if histories is not None and root.history_id is not None and root.continuation is not None:
            # Reuse the execution projection's owner read for history and head,
            # as the page capture does, rather than reopen metadata for bodies.
            await executions.prefetch_timeline_records(
                (execution_id,),
                additional_records={
                    sessions.state_store: histories.history_record_keys(root.history_id),
                },
            )
        # As for session_detail, session policy authorizes the reader, not the
        # actor who admitted the execution. Validate durable membership below.
        records = await executions.get_timeline_many(
            (execution_id,), tenant_id=principal.tenant_id,
        )
        execution = records.get(execution_id)
        if (execution is None or execution.session_id != session_id
                or execution.parent_execution_id is not None):
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        pending = (
            root.active_execution_id == execution_id
            and root.status in {SessionStatus.OPEN, SessionStatus.CLOSING}
            and execution.completed_at is None
            and execution.status in {
                ExecutionStatus.PENDING_START, ExecutionStatus.STARTED, ExecutionStatus.FINALIZING,
                ExecutionStatus.WAITING_DEFERRED, ExecutionStatus.WAITING_RETRY, ExecutionStatus.CANCELLING,
            }
        )
        commit = await sessions.pending_turn_commit_in_transaction(
            group.transaction(sessions.state_store), session_id=session_id,
            execution_id=execution_id, allow_unadmitted=True, allow_pending=pending,
        )
        if commit is None:
            raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        if execution.completed_at is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_capture", "reason": "timeline_committed_turn_not_completed"},
            )
        history_captures: dict[str, tuple[ConversationHistoryRepository, ConversationHistoryRecord, TranscriptHeadRecord]] = {}
        if (histories is not None and root.history_id is not None and root.continuation is not None
                and commit.end_message_index > commit.start_message_index):
            captured = await histories.get_with_head_in_transaction(
                group.transaction(sessions.state_store), root.history_id, tenant_id=histories.tenant_id,
            )
            if captured is None:
                raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
            history_captures[root.history_id] = histories, *captured
        ref = SessionTurnRef(session_id, commit.turn_seq, execution_id)
        return SessionTimelineCapture(
            root, ((root, (ref,)),), None, records,
            {(session_id, commit.turn_seq): commit}, histories=history_captures,
        )

    state = await executions.read_content(capture, stores=(sessions.state_store,))
    page = await project_captured_session_timeline(
        state, transcript_store, cursor_signer, session_id=session_id,
        tenant_id=principal.tenant_id, transcript_tenant_id=sessions.tenant_id,
    )
    if len(page.items) != 1 or page.items[0].execution_id != execution_id:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "session_timeline_project_session_turn", "reason": "timeline_turn_projection_missing"},
        )
    return page.items[0]


async def project_captured_session_timeline(
    state: SessionTimelineCapture,
    transcript_store: SessionTimelineTranscriptStore,
    cursor_signer: CursorSigner,
    *,
    session_id: str,
    tenant_id: str,
    transcript_tenant_id: str,
) -> Page[SessionTurn]:
    """Load transcript bodies after the captured metadata scope has closed."""
    blocks = state.blocks
    next_coordinate = state.next_coordinate
    refs = tuple(ref for _record, values in blocks for ref in values)
    if not refs:
        return Page((), None)
    execution_records = state.executions
    commits = state.commits
    messages: dict[str, tuple[ModelMessage, ...]] = {}
    message_bases: dict[str, int] = {}
    for record, values in blocks:
        if not values:
            continue
        committed = tuple(
            value for (source_id, _sequence), value in commits.items()
            if source_id == record.session_id and value.end_message_index > value.start_message_index
        )
        if not committed:
            continue
        if record.continuation is None:
            raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        range_start = min(item.start_message_index for item in committed)
        range_end = max(item.end_message_index for item in committed)
        history_capture = state.histories.get(record.history_id)
        if history_capture is not None and type(transcript_store) is ConversationPersistence:
            source = transcript_store.iter_conversation_message_range(
                history_id=record.history_id,
                agent_run_id=record.continuation.agent_run_id,
                tenant_id=transcript_tenant_id, start=range_start, end=range_end,
                history_capture=history_capture,
            )
        else:
            source = transcript_store.iter_conversation_message_range(
                history_id=record.history_id,
                agent_run_id=record.continuation.agent_run_id,
                tenant_id=transcript_tenant_id, start=range_start, end=range_end,
            )
        loaded = cast(
            tuple[ModelMessage, ...],
            tuple(
                [
                    item
                    async for item in source
                ]
            ),
        )
        if len(loaded) != range_end - range_start:
            raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
        messages[record.session_id] = loaded
        message_bases[record.session_id] = range_start

    turns: list[SessionTurn] = []
    for ref in refs:
        commit = commits.get((ref.session_id, ref.turn_seq))
        execution = execution_records[ref.execution_id]
        updated_at = _turn_updated_at(ref, execution, commit)
        transcript: tuple[ModelMessage, ...] = ()
        output: JsonValue = None
        if commit is not None:
            if commit.end_message_index > commit.start_message_index:
                base = message_bases[ref.session_id]
                source = messages[ref.session_id]
                start = commit.start_message_index - base
                end = commit.end_message_index - base
                if start < 0 or end > len(source) or end <= start:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "session_timeline_project_captured_session_timeline", "reason": "timeline_slice_out_of_range"},
                    )
                transcript = source[start:end]
            payload = _committed_output_payload(execution)
            if payload is not None:
                output = await _committed_output(payload, transcript_store)
        stored_input = execution.stored_user_input
        user_input = (stored_user_input_view(stored_input)
                      if _has_materialized_input_view(stored_input)
                      else await load_stored_input_view(stored_input, transcript_store.read_execution_payload))
        turns.append(_format_session_turn(ref, execution, updated_at, user_input, commit is not None, transcript, output))
    next_cursor = (
        None
        if next_coordinate is None
        else _timeline_cursor(
            tenant_id=tenant_id,
            session_id=session_id,
            source_session_id=next_coordinate[0],
            before_turn_seq=next_coordinate[1],
            signer=cursor_signer,
        )
    )
    return Page(tuple(turns), next_cursor)


def _turn_updated_at(
    ref: SessionTurnRef,
    execution: ExecutionRecord | ExecutionTimelineRecord,
    commit: SessionTurnCommit | None,
) -> datetime:
    if execution.session_id != ref.session_id or execution.parent_execution_id is not None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "session_timeline_turn_updated_at", "reason": "timeline_execution_identity_mismatch"},
        )
    if commit is not None:
        if (commit.execution_id != ref.execution_id or commit.session_id != ref.session_id
                or execution.completed_at is None or execution.result is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_turn_updated_at", "reason": "timeline_commit_identity_or_result_mismatch"},
            )
        return execution.completed_at
    if execution.conversation and execution.status in {
        ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
    }:
        raise AIError(
            ErrorCode.STORAGE_RECOVERY_REQUIRED,
            safe_details={"phase": "session_history_readback", "reason": "terminal_conversation_timestamp_missing"},
        )
    if execution.status is ExecutionStatus.SUCCEEDED:
        raise AIError(ErrorCode.SESSION_HISTORY_UNAVAILABLE)
    return execution.updated_at


def _committed_output_payload(execution: ExecutionRecord | ExecutionTimelineRecord) -> StoredPayload | None:
    if execution.status is ExecutionStatus.SUCCEEDED:
        if execution.result is None or execution.result.output is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_committed_output_payload", "reason": "committed_output_missing"},
            )
        return execution.result.output
    if execution.status not in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "session_timeline_committed_output_payload", "reason": "committed_terminal_status_invalid"},
        )
    return None


def _format_session_turn(
    ref: SessionTurnRef,
    execution: ExecutionRecord | ExecutionTimelineRecord,
    updated_at: datetime,
    user_input: JsonValue,
    committed: bool,
    messages: tuple[ModelMessage, ...],
    output: JsonValue,
) -> SessionTurn:
    return SessionTurn(
        ref.execution_id, execution.status, execution.created_at, updated_at, user_input, committed,
        _timeline_items(messages), execution.error_code, execution.safe_error_details, output=output,
        process=_project_turn_tool_process(messages),
    )


def _project_turn_tool_process(messages: tuple[ModelMessage, ...]) -> tuple[ToolProcessItem, ...]:
    """Summarize root transcript tool calls in occurrence order, without inferring outcomes."""
    calls: dict[str, ToolProcessItem] = {}
    for message_seq, message in enumerate(messages, start=1):
        if isinstance(message, ModelResponse):
            previews = (message.metadata or {}).get(TOOL_ARGUMENT_PREVIEWS_METADATA_KEY)
            for part_index, part in enumerate(message.parts):
                if isinstance(part, ToolCallPart):
                    preview = previews.get(part.tool_call_id) if isinstance(previews, Mapping) else None
                    calls.setdefault(
                        part.tool_call_id,
                        ToolProcessItem(
                            f"tool:{part.tool_call_id}", part.tool_name, "UNCONFIRMED", (message_seq, part_index),
                            argument_preview=preview if isinstance(preview, str) else None,
                        ),
                    )
        elif isinstance(message, ModelRequest):
            durations = (message.metadata or {}).get(TOOL_ELAPSED_MS_METADATA_KEY)
            for part in message.parts:
                if not isinstance(part, ToolReturnPart):
                    continue
                call = calls.get(part.tool_call_id)
                if call is None or part.tool_name != call.tool_name:
                    continue
                status: ToolProcessStatus
                if part.outcome == "success":
                    status = "SUCCEEDED"
                elif part.outcome in ("failed", "denied", "retried"):
                    status = "FAILED"
                elif part.outcome == "interrupted" and not (
                    isinstance(part.metadata, Mapping)
                    and part.metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY) is True
                ):
                    status = "INTERRUPTED"
                else:
                    continue
                elapsed = durations.get(part.tool_call_id) if isinstance(durations, Mapping) else None
                reason = (ErrorCode.AUTHORIZATION_DENIED if part.outcome == "denied"
                          else ErrorCode.TOOL_RETRY_REQUIRED if part.outcome == "retried" else None)
                calls[part.tool_call_id] = replace(
                    call, status=status, elapsed_ms=elapsed if type(elapsed) is int and elapsed >= 0 else None,
                    error_code=reason,
                    error_message=tool_error_message(part),
                )
    return tuple(calls.values())



def project_materialized_session_turn(
    ref: SessionTurnRef,
    commit: SessionTurnCommit,
    execution: ExecutionRecord | ExecutionTimelineRecord,
    messages: tuple[ModelMessage, ...],
    *,
    inline_output: StoredPayload | None = None,
) -> SessionTurn | None:
    """Project a confirmed exact local turn, or leave projection to the source reader."""
    if (commit.turn_seq != ref.turn_seq or execution.execution_id != ref.execution_id
            or len(messages) != commit.end_message_index - commit.start_message_index):
        return None
    updated_at = _turn_updated_at(ref, execution, commit)
    payload = _committed_output_payload(execution)
    if payload is not None and payload.kind != "inline":
        if (inline_output is None or inline_output.kind != "inline" or inline_output.encoding != "json"
                or (inline_output.digest, inline_output.size) != (payload.digest, payload.size)):
            return None
        payload = inline_output
    if payload is not None and payload.encoding not in {"utf-8", "json"}:
        return None
    user_input = execution.stored_user_input
    if not _has_materialized_input_view(user_input):
        return None
    return _format_session_turn(
        ref, execution, updated_at, stored_user_input_view(user_input), True, messages,
        None if payload is None else normalize_json_value(payload.decode()),
    )


def _has_materialized_input_view(value: StoredUserInput) -> bool:
    return value.view is not None or (value.payload.kind == "inline" and value.payload.encoding != "json-attachments")


async def load_stored_input_view(
    value: StoredUserInput, read_payload: Callable[[StoredPayload], Awaitable[bytes]],
) -> dict[str, JsonValue]:
    if value.view is not None or (value.payload.kind == "inline"
            and value.payload.encoding != "json-attachments"):
        return stored_user_input_view(value)
    try:
        raw = await read_payload(value.payload)
        payload = (StoredPayload.inline_text(raw.decode("utf-8")) if value.codec == "text"
                   else StoredPayload.inline_json(json.loads(raw.decode("utf-8"))))
        if payload.digest != value.payload.digest or payload.size != value.payload.size:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "session_timeline_load_stored_input_view", "reason": "stored_input_payload_identity_mismatch"},
            )
        return stored_user_input_view(replace(value, payload=payload))
    except AIError:
        raise
    except (UnicodeDecodeError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "session_timeline_load_stored_input_view", "reason": "stored_input_decode_failed"},
        ) from error


async def _committed_output(
    payload: StoredPayload, transcript_store: SessionTimelineTranscriptStore,
) -> JsonValue:
    try:
        if payload.kind == "inline":
            value = payload.decode()
        else:
            raw = await transcript_store.read_execution_payload(payload)
            value = raw.decode("utf-8") if payload.encoding == "utf-8" else json.loads(raw.decode("utf-8"))
        return normalize_json_value(value)
    except AIError:
        raise
    except (UnicodeDecodeError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "session_timeline_committed_output", "reason": "committed_output_decode_failed"},
        ) from error


__all__ = [
    "SessionTimelineCapture",
    "SessionTimelineTranscriptStore",
    "load_stored_input_view",
    "capture_session_refresh",
    "capture_session_timeline",
    "project_captured_session_timeline",
    "project_session_timeline",
    "project_materialized_session_turn",
    "project_session_turn",
]

