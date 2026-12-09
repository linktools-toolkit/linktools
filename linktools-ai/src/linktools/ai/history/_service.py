#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Authorized read-only execution query and history service."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace

from ..core import JsonValue

from ..core import (
    AuthorizationAction,
    AuthorizationPolicy,
    CursorSigner,
    Page,
    Principal,
    ResourceKind,
    ResourceRef,
    canonical_sha256,
    principal_identity_payload,
)
from ..errors import AIError, ErrorCode
from ..core import decode_cursor as decode_runtime_cursor
from ..core import encode_cursor as encode_runtime_cursor
from ._projection import StepExecutionHistoryReader
from ..execution.ranges import model_interaction_update_ranges
from ..execution import (
    AttachmentFact,
    ExecutionHistoryItem,
    ExecutionHistoryReader,
    ExecutionHistoryService,
    ExecutionTraceItem,
    ExecutionView,
    ListExecutionRequest,
    ModelInteractionItem,
    ModelInteractionReadBoundary,
    ModelInteractionSubscription,
    TranscriptItem,
    UsageReadCutoff,
    UsageSummary,
    project_execution_view,
)
from ..execution import ExecutionRecord
from ..persistence.contracts import ExecutionRepository
from ..persistence.repositories import ExecutionRepositoryImpl

_CURSOR_RESOURCE_KIND = "EXECUTION"


class DefaultExecutionHistoryService:
    """Expose execution history projections through the Runtime auth boundary."""

    def __init__(
        self,
        executions: ExecutionRepository,
        authorization: AuthorizationPolicy,
        reader: ExecutionHistoryReader,
        cursor_signer: "CursorSigner | None" = None,
        *,
        pending_execution: Callable[..., Awaitable[ExecutionRecord | None]] | None = None,
    ) -> None:
        self._executions = executions
        self._authorization = authorization
        self._reader = reader
        self._cursor_signer = cursor_signer
        self._pending_execution = pending_execution

    async def read_model_interactions(
        self, execution_id: str, *, principal: Principal, identities: tuple[tuple[int, int], ...],
        include_content: bool = False, include_client_requests: bool = False,
    ) -> tuple[ModelInteractionItem, ...]:
        await self._authorize_metadata(execution_id, principal)
        return await self._reader.read_model_interactions(
            execution_id, tenant_id=principal.tenant_id, identities=identities,
            include_content=include_content, include_client_requests=include_client_requests,
        )

    async def inspect(
        self, execution_id: str, *, principal: Principal
    ) -> ExecutionView:
        return await self._authorize_view(execution_id, principal)

    async def list(self, request: ListExecutionRequest) -> Page[ExecutionView]:
        signer = self._cursor_signer
        if signer is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        filter_digest = _execution_filter_digest(request)
        repository_cursor = _decode_execution_cursor(
            request.cursor,
            tenant_id=request.principal.tenant_id,
            filter_digest=filter_digest,
            signer=signer,
        )
        views: list[ExecutionView] = []
        scanned = 0
        builtin_views = type(self._executions) is ExecutionRepositoryImpl
        list_candidates = (self._executions.list_view_candidates if builtin_views
                           else self._executions.list_candidates)
        while scanned < 1000:
            page = await list_candidates(
                tenant_id=request.principal.tenant_id,
                session_id=request.session_id,
                parent_execution_id=request.parent_execution_id,
                cursor=repository_cursor,
                limit=1000 - scanned,
            )
            if not page.items:
                break
            for index, candidate in enumerate(page.items):
                scanned += 1
                record = candidate.view if builtin_views else candidate.record
                if request.session_id is not None and (
                    record.session_id != request.session_id
                ):
                    continue
                if request.parent_execution_id is not None and (
                    record.parent_execution_id != request.parent_execution_id
                ):
                    continue
                if request.agent_id is not None and record.agent_id != request.agent_id:
                    continue
                resource = ResourceRef(
                    ResourceKind.EXECUTION,
                    record.execution_id,
                    request.principal.tenant_id,
                )
                try:
                    await self._authorization.authorize(
                        request.principal,
                        AuthorizationAction.EXECUTION_READ,
                        resource,
                    )
                except AIError as error:
                    if error.code is not ErrorCode.AUTHORIZATION_DENIED:
                        raise
                    continue
                views.append(record if builtin_views else project_execution_view(record))
                if len(views) == request.limit:
                    has_more = page.has_more or index + 1 < len(page.items)
                    return Page(
                        tuple(views),
                        _encode_execution_cursor(
                            request.principal.tenant_id,
                            filter_digest,
                            candidate.cursor,
                            signer,
                        )
                        if has_more
                        else None,
                    )
            repository_cursor = page.items[-1].cursor
            if not page.has_more:
                break
        next_cursor = None
        if scanned >= 1000 and page.items and page.has_more:
            next_cursor = _encode_execution_cursor(
                request.principal.tenant_id,
                filter_digest,
                page.items[-1].cursor,
                signer,
            )
        return Page(tuple(views), next_cursor)

    async def trace(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: "str | None" = None,
        limit: int = 100,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        step_index: int | None = None,
        tool_call_id: str | None = None,
    ) -> Page[ExecutionTraceItem]:
        await self._authorize_metadata(execution_id, principal)
        filters = {
            "agent_run_seq": agent_run_seq,
            "model_request_seq": model_request_seq,
            "step_index": step_index,
            "tool_call_id": tool_call_id,
        }
        _validate_history_filters(filters)
        filter_digest = canonical_sha256(
            {
                "execution_id": execution_id,
                "query_kind": "trace",
                "filters": filters,
            }
        )
        inner_cursor = self._decode_query_cursor(
            cursor,
            tenant_id=self._executions.tenant_id,
            query_kind="trace",
            filter_digest=filter_digest,
        )
        page = await self._reader.trace(
            execution_id,
            tenant_id=self._executions.tenant_id,
            cursor=inner_cursor,
            limit=limit,
            agent_run_seq=agent_run_seq,
            model_request_seq=model_request_seq,
            step_index=step_index,
            tool_call_id=tool_call_id,
        )
        return Page(
            page.items,
            self._encode_query_cursor(
                page.next_cursor,
                tenant_id=self._executions.tenant_id,
                query_kind="trace",
                filter_digest=filter_digest,
            ),
        )

    async def transcript(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: "str | None" = None,
        include_content: bool = False,
        limit: int = 100,
    ) -> Page[TranscriptItem]:
        await self._authorize_metadata(execution_id, principal)
        filter_digest = self._content_filter_digest(
            execution_id, "transcript", include_content,
        )
        inner_cursor = self._decode_query_cursor(
            cursor,
            tenant_id=self._executions.tenant_id,
            query_kind="transcript",
            filter_digest=filter_digest,
        )
        page = await self._reader.transcript(
            execution_id,
            tenant_id=self._executions.tenant_id,
            cursor=inner_cursor,
            limit=limit,
        )
        items = (
            page.items
            if include_content
            else tuple(
                TranscriptItem(
                    item.execution_id,
                    item.message_seq,
                    None,
                    False,
                )
                for item in page.items
            )
        )
        return Page(
            items,
            self._encode_query_cursor(
                page.next_cursor,
                tenant_id=self._executions.tenant_id,
                query_kind="transcript",
                filter_digest=filter_digest,
            ),
        )

    async def history(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: "str | None" = None,
        include_content: bool = False,
        limit: int = 100,
        model_request_seq: int | None = None,
        step_index: int | None = None,
        agent_run_seq: int | None = None,
        tool_call_id: str | None = None,
        message_seq: int | None = None,
        part_index: int | None = None,
    ) -> Page[ExecutionHistoryItem]:
        authorized_executions: dict[str, ExecutionRepository] = {}
        if (type(self) is DefaultExecutionHistoryService
                and type(self._reader) is StepExecutionHistoryReader
                and type(self._executions) is ExecutionRepositoryImpl):
            await self._authorize_header(execution_id, principal)
            pending = (None if self._pending_execution is None else
                       await self._pending_execution(execution_id, tenant_id=principal.tenant_id))
            if pending is None:
                authorized_executions["authorized_executions"] = self._executions
        else:
            await self._authorize_metadata(execution_id, principal)
        filters = {
            "agent_run_seq": agent_run_seq,
            "model_request_seq": model_request_seq,
            "step_index": step_index,
            "tool_call_id": tool_call_id,
            "message_seq": message_seq,
            "part_index": part_index,
        }
        _validate_history_filters(filters)
        filter_digest = self._content_filter_digest(
            execution_id, "history", include_content,
            filters,
        )
        inner_cursor = self._decode_query_cursor(
            cursor,
            tenant_id=self._executions.tenant_id,
            query_kind="history",
            filter_digest=filter_digest,
        )
        page = await self._reader.history(
            execution_id,
            tenant_id=self._executions.tenant_id,
            cursor=inner_cursor,
            limit=limit,
            agent_run_seq=agent_run_seq,
            model_request_seq=model_request_seq,
            step_index=step_index,
            tool_call_id=tool_call_id,
            message_seq=message_seq,
            part_index=part_index,
            **authorized_executions,
        )
        items = (
            page.items
            if include_content
            else tuple(
                ExecutionHistoryItem(
                    execution_id=item.execution_id,
                    message_seq=item.message_seq,
                    item_kind=item.item_kind,
                    content=None,
                    tool_name=item.tool_name,
                    tool_call_id=item.tool_call_id,
                    content_included=False,
                    agent_run_seq=item.agent_run_seq,
                    model_request_seq=item.model_request_seq,
                    step_index=item.step_index,
                    tool_operation_id=item.tool_operation_id,
                    started_at=item.started_at,
                    finished_at=item.finished_at,
                    duration_ns=item.duration_ns,
                    status=item.status,
                    tool_delivery=item.tool_delivery,
                    delegate_result=item.delegate_result,
                    mcp_selector=item.mcp_selector,
                    part_index=item.part_index,
                )
                for item in page.items
            )
        )
        return Page(
            items,
            self._encode_query_cursor(
                page.next_cursor,
                tenant_id=self._executions.tenant_id,
                query_kind="history",
                filter_digest=filter_digest,
            ),
        )

    async def read_model_interaction_updates(
        self, execution_id: str, *, principal: Principal,
        after_cutoffs: tuple[UsageReadCutoff, ...] = (), limit: int = 200,
    ) -> tuple[ModelInteractionReadBoundary, tuple[ModelInteractionItem, ...]]:
        """Authorize one bounded capture-and-suffix operation before opening its read scope."""
        if type(self) is DefaultExecutionHistoryService and type(self._reader) is StepExecutionHistoryReader:
            await self._authorize_header(execution_id, principal)
            return await self._reader.read_authorized_model_interaction_updates(
                execution_id, tenant_id=principal.tenant_id, executions=self._executions,
                after_cutoffs=after_cutoffs, limit=limit,
            )
        return await _read_model_interaction_updates(
            self, execution_id, principal=principal, after_cutoffs=after_cutoffs, limit=limit,
        )

    async def capture_model_interaction_cutoffs(
        self, execution_id: str, *, principal: Principal,
    ) -> ModelInteractionReadBoundary:
        if type(self._reader) is StepExecutionHistoryReader:
            await self._authorize_header(execution_id, principal)
            return await self._reader.capture_authorized_model_interaction_cutoffs(
                execution_id, tenant_id=principal.tenant_id,
                executions=self._executions,
            )
        await self._authorize_metadata(execution_id, principal)
        return await self._reader.capture_model_interaction_cutoffs(
            execution_id, tenant_id=principal.tenant_id,
        )

    async def read_model_interaction_metadata(
        self, execution_id: str, *, principal: Principal, agent_run_seq: int,
        after_model_request_seq: int, through_model_request_seq: int, limit: int = 200,
    ) -> tuple[ModelInteractionItem, ...]:
        if type(self._reader) is StepExecutionHistoryReader:
            await self._authorize_header(execution_id, principal)
            return await self._reader.read_authorized_model_interaction_metadata(
                execution_id, tenant_id=principal.tenant_id, executions=self._executions,
                agent_run_seq=agent_run_seq, after_model_request_seq=after_model_request_seq,
                through_model_request_seq=through_model_request_seq, limit=limit,
            )
        await self._authorize_metadata(execution_id, principal)
        return await self._reader.read_model_interaction_metadata(
            execution_id, tenant_id=principal.tenant_id, agent_run_seq=agent_run_seq,
            after_model_request_seq=after_model_request_seq,
            through_model_request_seq=through_model_request_seq, limit=limit,
        )

    async def subscribe_model_interactions(
        self, execution_id: str, *, principal: Principal,
    ) -> ModelInteractionSubscription | None:
        if type(self._reader) is StepExecutionHistoryReader:
            await self._authorize_header(execution_id, principal)
            return await self._reader.subscribe_authorized_model_interactions(
                execution_id, tenant_id=principal.tenant_id,
                executions=self._executions,
            )
        await self._authorize_metadata(execution_id, principal)
        return await self._reader.subscribe_model_interactions(execution_id, tenant_id=principal.tenant_id)

    async def model_interactions(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: "str | None" = None,
        include_content: bool = False,
        include_client_requests: bool = False,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        limit: int = 100,
        cutoffs: "tuple[UsageReadCutoff, ...] | None" = None,
    ) -> Page[ModelInteractionItem]:
        await self._authorize_metadata(execution_id, principal)
        if not isinstance(include_client_requests, bool):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        selectors = {
            "agent_run_seq": agent_run_seq,
            "model_request_seq": model_request_seq,
        }
        _validate_history_filters(selectors)
        filters = {name: value for name, value in selectors.items() if value is not None}
        if include_client_requests:
            filters["include_client_requests"] = True
        filter_digest = self._content_filter_digest(
            execution_id, "model_interactions", include_content, filters or None,
        )
        inner_cursor = self._decode_query_cursor(
            cursor,
            tenant_id=self._executions.tenant_id,
            query_kind="model_interactions",
            filter_digest=filter_digest,
        )
        page = await self._reader.model_interactions(
            execution_id,
            tenant_id=self._executions.tenant_id,
            cursor=inner_cursor,
            limit=limit,
            cutoffs=cutoffs,
            include_content=include_content,
            **({"include_client_requests": include_client_requests} if include_client_requests is not False else {}),
            **({"agent_run_seq": agent_run_seq} if agent_run_seq is not None else {}),
            **({"model_request_seq": model_request_seq} if model_request_seq is not None else {}),
        )
        return Page(
            page.items,
            self._encode_query_cursor(
                page.next_cursor,
                tenant_id=self._executions.tenant_id,
                query_kind="model_interactions",
                filter_digest=filter_digest,
            ),
        )

    async def attachment_facts(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cursor: "str | None" = None,
        limit: int = 100,
    ) -> Page[AttachmentFact]:
        await self._authorize_metadata(execution_id, principal)
        return await self._reader.attachment_facts(
            execution_id,
            tenant_id=self._executions.tenant_id,
            cursor=cursor,
            limit=limit,
        )

    async def usage(
        self,
        execution_id: str,
        *,
        principal: Principal,
        cutoffs: "tuple[UsageReadCutoff, ...] | None" = None,
    ) -> UsageSummary:
        await self._authorize_metadata(execution_id, principal)
        return await self._reader.usage(
            execution_id,
            tenant_id=self._executions.tenant_id,
            cutoffs=cutoffs,
        )

    async def batch_listed_usage(
        self, views: Sequence[ExecutionView], *, principal: Principal,
    ) -> tuple[UsageSummary, ...] | None:
        """Summarize a listed page with batch reads when its owners permit it."""
        executions = self._executions
        reader = self._reader
        if (
            len(views) < 2
            or type(executions) is not ExecutionRepositoryImpl
            or type(reader) is not StepExecutionHistoryReader
            or self._pending_execution is not None
            or not reader.can_batch_durable_usage()
        ):
            return None

        execution_ids = tuple(view.execution_id for view in views)
        headers = await executions.get_headers(execution_ids, tenant_id=principal.tenant_id)
        for execution_id in execution_ids:
            header = headers.get(execution_id)
            if header is None:
                raise AIError(ErrorCode.AUTHORIZATION_DENIED)
            await self._authorization.authorize(principal, AuthorizationAction.EXECUTION_READ, header)
        observations = await executions.get_observations(execution_ids, tenant_id=principal.tenant_id)
        if any(execution_id not in observations for execution_id in execution_ids):
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        refreshed: list[ExecutionView] = []
        for view in views:
            observation = observations[view.execution_id]
            refreshed.append(replace(
                view, status=observation.status, agent_run_seq=observation.agent_run_seq,
                durable_trace=observation.durable_trace,
            ))
        durable = tuple(view for view in refreshed if view.durable_trace)
        results = await reader.usage_for_durable_observations(durable, tenant_id=principal.tenant_id)
        summaries = {view.execution_id: result for view, result in zip(durable, results, strict=True)}
        return tuple([
            summaries[view.execution_id] if view.durable_trace else
            await reader.usage_for_execution(view.execution_id, view, tenant_id=principal.tenant_id)
            for view in refreshed
        ])

    def _content_filter_digest(
        self,
        execution_id: str,
        query_kind: str,
        include_content: bool,
        filters: Mapping[str, JsonValue] | None = None,
    ) -> str:
        if not isinstance(include_content, bool):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        return canonical_sha256(
            {
                "execution_id": execution_id,
                "query_kind": query_kind,
                "include_content": include_content,
                "filters": filters,
            }
        )

    def _decode_query_cursor(
        self,
        cursor: "str | None",
        *,
        tenant_id: str,
        query_kind: str,
        filter_digest: str,
    ) -> "str | None":
        if cursor is None:
            return None
        signer = self._cursor_signer
        if signer is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        payload = decode_runtime_cursor(
            cursor,
            signer,
            tenant_id=tenant_id,
            resource_kind=f"EXECUTION_{query_kind.upper()}",
            filter_digest=filter_digest,
        )
        if payload.revision != 0:
            raise AIError(ErrorCode.CURSOR_INVALID)
        return payload.position

    def _encode_query_cursor(
        self,
        cursor: "str | None",
        *,
        tenant_id: str,
        query_kind: str,
        filter_digest: str,
    ) -> "str | None":
        if cursor is None:
            return None
        signer = self._cursor_signer
        if signer is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        return encode_runtime_cursor(
            signer,
            tenant_id=tenant_id,
            resource_kind=f"EXECUTION_{query_kind.upper()}",
            filter_digest=filter_digest,
            position=cursor,
        )

    async def _authorize_header(
        self,
        execution_id: str,
        principal: Principal,
        *, capture_configuration: bool = False,
    ) -> Callable[[], Awaitable[None]] | None:
        tenant_id = principal.tenant_id
        pending = (None if self._pending_execution is None else
                   await self._pending_execution(execution_id, tenant_id=tenant_id))
        source_hint = None
        if pending is not None:
            header = ResourceRef(ResourceKind.EXECUTION, execution_id, tenant_id, pending.principal_id)
        elif capture_configuration and type(self._executions) is ExecutionRepositoryImpl:
            header, source_hint = await self._executions.capture_header(execution_id, tenant_id=tenant_id)
        else:
            header = await self._executions.get_header(execution_id, tenant_id=tenant_id)
        if header is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        await self._authorization.authorize(
            principal,
            AuthorizationAction.EXECUTION_READ,
            header,
        )
        return source_hint

    async def _authorize_metadata(
        self,
        execution_id: str,
        principal: Principal,
    ) -> None:
        await self._authorize_header(execution_id, principal)
        if self._pending_execution is not None:
            pending = await self._pending_execution(execution_id, tenant_id=principal.tenant_id)
            if pending is not None:
                return
        if await self._executions.get_header(execution_id, tenant_id=principal.tenant_id) is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)

    async def _authorize_view(
        self,
        execution_id: str,
        principal: Principal,
    ) -> ExecutionView:
        await self._authorize_header(execution_id, principal)
        if self._pending_execution is not None:
            pending = await self._pending_execution(execution_id, tenant_id=principal.tenant_id)
            if pending is not None:
                return project_execution_view(pending)
        record = await self._executions.get_view(
            execution_id,
            tenant_id=principal.tenant_id,
        )
        if record is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        return record[1]


async def _read_model_interaction_updates(
    service: ExecutionHistoryService, execution_id: str, *, principal: Principal,
    after_cutoffs: tuple[UsageReadCutoff, ...], limit: int,
) -> tuple[ModelInteractionReadBoundary, tuple[ModelInteractionItem, ...]]:
    """Compose existing public operations for services without the optional read."""
    boundary = await service.capture_model_interaction_cutoffs(execution_id, principal=principal)
    items: list[ModelInteractionItem] = []
    for run, after, through in model_interaction_update_ranges(execution_id, boundary, after_cutoffs, limit):
        rows = await service.read_model_interaction_metadata(
            execution_id, principal=principal, agent_run_seq=run,
            after_model_request_seq=after, through_model_request_seq=through, limit=through - after,
        )
        if not rows:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "history_read_model_interaction_updates", "reason": "model_interaction_update_rows_missing"},
            )
        items.extend(rows)
    return boundary, tuple(items)


def _validate_history_filters(filters: Mapping[str, JsonValue]) -> None:
    for name, value in filters.items():
        if value is None:
            continue
        if name == "tool_call_id":
            valid = isinstance(value, str) and bool(value)
        else:
            minimum = 0 if name in {"step_index", "part_index"} else 1
            valid = isinstance(value, int) and not isinstance(value, bool) and value >= minimum
        if not valid:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"field": name})


def _execution_filter_digest(request: ListExecutionRequest) -> str:
    return canonical_sha256(
        {
            "principal": principal_identity_payload(request.principal),
            "session_id": request.session_id,
            "agent_id": request.agent_id,
            "parent_execution_id": request.parent_execution_id,
        }
    )


def _encode_execution_cursor(
    tenant_id: str,
    filter_digest: str,
    repository_cursor: str,
    signer: CursorSigner,
) -> str:
    return encode_runtime_cursor(
        signer,
        tenant_id=tenant_id,
        resource_kind=_CURSOR_RESOURCE_KIND,
        filter_digest=filter_digest,
        position=repository_cursor,
    )


def _decode_execution_cursor(
    cursor: str | None,
    *,
    tenant_id: str,
    filter_digest: str,
    signer: CursorSigner,
) -> str | None:
    if cursor is None:
        return None
    payload = decode_runtime_cursor(
        cursor,
        signer,
        tenant_id=tenant_id,
        resource_kind=_CURSOR_RESOURCE_KIND,
        filter_digest=filter_digest,
    )
    if payload.revision != 0:
        raise AIError(ErrorCode.CURSOR_INVALID)
    return payload.position


__all__ = ["DefaultExecutionHistoryService"]
