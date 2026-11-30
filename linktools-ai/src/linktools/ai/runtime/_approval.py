#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Authorized approval resolution over the recovery deferred frontier."""

import asyncio
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Protocol

from ._session_deferred import SessionDeferredCommands, SessionTurnKey

from linktools.core import environ
from ..core import (
    ApprovalDecision,
    ApprovalStatus,
    AuthorizationAction,
    AuthorizationPolicy,
    Principal,
    ResourceKind,
    ResourceRef,
    ExecutionStatus,
    canonical_sha256,
    normalize_json_value,
    principal_identity_payload,
)
from ..errors import AIError, ErrorCode
from ..storage import ObjectStore, StoredPayload
from ..persistence.objects import read_runtime_object
from ..execution import ApprovalDecisionRequest, ApprovalDecisionResult, ApprovalView
from ..execution import ExecutionRecord, ExecutionRecoveryState, PendingToolContinuation
from ..persistence.contracts import (
    deferred_resource_id,
    ApprovalRecord,
    ApprovalRepository,
    ExecutionRepository,
    PendingDeferredCall,
)


_logger = environ.get_logger("ai.runtime.approval")


class _DeferredContinuation(Protocol):
    async def reconcile_deferred(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> None: ...


class DefaultApprovalService:
    """Resolve human decisions without owning pending tool context."""

    def __init__(
        self,
        approvals: ApprovalRepository,
        executions: ExecutionRepository,
        authorization: AuthorizationPolicy,
        *,
        objects: ObjectStore,
        continuation: _DeferredContinuation | None = None,
        session_deferred: SessionDeferredCommands | None = None,
    ) -> None:
        self._approvals = approvals
        self._executions = executions
        self._authorization = authorization
        self._objects = objects
        self._continuation = continuation
        self._session_deferred = session_deferred

    async def list(
        self,
        execution_id: str | SessionTurnKey,
        *,
        principal: Principal,
    ) -> tuple[ApprovalView, ...]:
        _, pending = await self._waiting(execution_id, principal=principal, action=AuthorizationAction.APPROVAL_READ)
        if pending is None:
            return ()
        if isinstance(execution_id, SessionTurnKey):
            execution_id = execution_id.turn_id
        views: list[ApprovalView] = []
        for item in pending.approvals:
            approval_id = deferred_resource_id(
                "approval-v1",
                principal.tenant_id,
                execution_id,
                pending.source_agent_run_id,
                item.tool_call_id,
            )
            record = await self._approvals.get(
                approval_id,
                tenant_id=principal.tenant_id,
            )
            if record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "approval_list", "reason": "linked_execution_missing"},
                )
            arguments = await _decode_arguments(self._objects, item.arguments_payload)
            views.append(
                ApprovalView(
                    approval_id,
                    record.status,
                    tool_name=item.tool_name,
                    arguments=arguments,
                    metadata=dict(item.metadata),
                )
            )
        return tuple(views)

    async def decide(
        self,
        execution_id: str | SessionTurnKey,
        request: ApprovalDecisionRequest,
    ) -> ApprovalDecisionResult:
        frontier, continuation = await self._waiting(
            execution_id, principal=request.principal, action=AuthorizationAction.APPROVAL_DECIDE,
        )
        if isinstance(execution_id, SessionTurnKey):
            execution_id = execution_id.turn_id
        pending = _pending_approval(
            continuation, execution_id, request.approval_id, tenant_id=request.principal.tenant_id,
        )
        if pending is None:
            raise AIError(ErrorCode.APPROVAL_CONFLICT)
        record = await self._approvals.get(
            request.approval_id,
            tenant_id=request.principal.tenant_id,
        )
        if record is None or record.execution_id != execution_id:
            raise AIError(ErrorCode.APPROVAL_CONFLICT)
        decision_digest = _decision_digest(request)
        idempotency_key = request.idempotency_key

        async def read_exact():
            observed = await self._approvals.get(request.approval_id, tenant_id=request.principal.tenant_id)
            return observed if _is_exact_replay(
                observed,
                execution_id=execution_id,
                idempotency_key=idempotency_key,
                decision=request.decision,
                principal_id=request.principal.principal_id,
                decision_digest=decision_digest,
                message=request.message,
                metadata=request.metadata,
            ) else None

        async def settle():
            try:
                updated = await self._approvals.decide(
                    request.approval_id,
                    tenant_id=request.principal.tenant_id,
                    expected_status=ApprovalStatus.PENDING,
                    idempotency_key=idempotency_key,
                    decision=request.decision,
                    principal_id=request.principal.principal_id,
                    decision_digest=decision_digest,
                    decided_at=datetime.now(timezone.utc),
                    decision_message=request.message,
                    resolution_metadata=request.metadata,
                )
            except AIError as error:
                if error.code is not ErrorCode.APPROVAL_CONFLICT:
                    raise
                updated = await read_exact()
                if updated is None:
                    raise
            return updated

        if frontier is None:
            updated = await settle()
        else:
            updated = await self._session_deferred.settle(
                frontier, self._approvals.state_store, settle, read_exact=read_exact,
            )
        if updated is None or updated.decision is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "approval_settlement", "reason": "decision_readback_missing"},
            )
        _logger.info(
            "approval resolved: execution=%s approval=%s decision=%s",
            execution_id,
            request.approval_id,
            updated.decision.value,
        )
        if frontier is not None:
            await self._session_deferred.resume(frontier, receipt_store=self._approvals.state_store)
        elif self._continuation is not None:
            await self._reconcile(execution_id, request.principal.tenant_id)
        return ApprovalDecisionResult(
            updated.approval_id,
            request.idempotency_key,
            updated.decision,
        )

    async def _waiting(self, execution_id: str | SessionTurnKey, *, principal: Principal, action: AuthorizationAction):
        if isinstance(execution_id, SessionTurnKey):
            if self._session_deferred is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            current = await self._session_deferred.read(execution_id, principal=principal, action=action)
            return (None, None) if current is None else current
        execution = await self._waiting_execution(execution_id, principal=principal, action=action)
        return None, None if execution is None else execution.recovery.pending_tools

    async def _waiting_execution(
        self,
        execution_id: str,
        *,
        principal: Principal,
        action: AuthorizationAction,
    ) -> ExecutionRecord | None:
        execution = await self._executions.state_store.read(
            lambda _transaction: self._executions.get(execution_id, tenant_id=principal.tenant_id)
        )
        if execution is None:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        await self._authorization.authorize(
            principal, action,
            ResourceRef(
                ResourceKind.EXECUTION, execution.execution_id, principal.tenant_id,
                execution.principal_id if execution.parent_execution_id is not None else None,
            ),
        )
        if execution.status is not ExecutionStatus.WAITING_DEFERRED:
            return None
        if (execution.recovery_state is not ExecutionRecoveryState.WAITING
                or execution.recovery is None or execution.recovery.pending_tools is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "approval_execution", "reason": "pending_checkpoint_missing"},
            )
        return execution

    async def _reconcile(self, execution_id: str, tenant_id: str) -> None:
        try:
            await self._continuation.reconcile_deferred(
                execution_id,
                tenant_id=tenant_id,
            )
        except asyncio.CancelledError:
            raise
        except AIError:
            raise
        except Exception as error:
            _logger.warning(
                "deferred approval reconciliation failed: execution=%s",
                execution_id,
                exc_info=environ.debug,
            )
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                retryable=True,
                safe_details={"phase": "approval_reconcile"},
            ) from error


def _pending_approval(
    continuation: PendingToolContinuation | None,
    execution_id: str,
    approval_id: str,
    *,
    tenant_id: str,
) -> PendingDeferredCall | None:
    if continuation is None:
        return None
    for pending in continuation.approvals:
        candidate = deferred_resource_id(
            "approval-v1",
            tenant_id,
            execution_id,
            continuation.source_agent_run_id,
            pending.tool_call_id,
        )
        if candidate == approval_id:
            return pending
    return None


async def _decode_arguments(objects: ObjectStore, payload: StoredPayload) -> object:
    if payload.kind == "inline":
        if payload.encoding not in {"json", "base64"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "approval_arguments", "reason": "inline_payload_encoding_invalid"},
            )
        try:
            value = payload.decode()
            return normalize_json_value(json.loads(value) if payload.encoding == "base64" else value)
        except (TypeError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "approval_arguments", "reason": "inline_payload_decode_failed"},
            ) from error
    try:
        raw = await read_runtime_object(objects, payload.ref)
        return normalize_json_value(json.loads(raw.decode("utf-8")))
    except (UnicodeError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "approval_arguments", "reason": "object_payload_decode_failed"},
        ) from error


def _decision_digest(request: ApprovalDecisionRequest) -> str:
    return canonical_sha256(
        {
            "approval_id": request.approval_id,
            "decision": request.decision.value,
            "message": request.message,
            "metadata": request.metadata,
            "decided_by": principal_identity_payload(request.principal),
        }
    )


def _is_exact_replay(
    record: ApprovalRecord | None,
    *,
    execution_id: str,
    idempotency_key: str,
    decision: ApprovalDecision,
    principal_id: str,
    decision_digest: str,
    message: str | None,
    metadata: Mapping[str, object],
) -> bool:
    expected_status = (
        ApprovalStatus.APPROVED
        if decision is ApprovalDecision.APPROVE
        else ApprovalStatus.DENIED
    )
    return bool(
        record is not None
        and record.execution_id == execution_id
        and record.status is expected_status
        and record.idempotency_key == idempotency_key
        and record.decision is decision
        and record.decided_by == principal_id
        and record.decision_digest == decision_digest
        and record.decision_message == message
        and dict(record.resolution_metadata) == dict(metadata)
    )


__all__ = ["DefaultApprovalService"]
