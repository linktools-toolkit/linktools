#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared Task repository lease and durable-result facts."""

from datetime import datetime
from ..core import TaskStatus
from ..errors import AIError, ErrorCode
from ..task import (
    TaskLease,
    TaskNodeView,
)


_COMMIT_READBACK_CODES = frozenset(
    {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}
)

def _resolve_task_execution_id(
    current: str | None,
    supplied: str | None,
) -> str | None:
    if current is None:
        return supplied
    if supplied is None or supplied == current:
        return current
    raise AIError(
        ErrorCode.STORAGE_INTEGRITY_ERROR,
        safe_details={"phase": "task_state_store", "reason": "node_execution_binding_does_not_match_supplied_execution"},
    )

def _require_live_task_lease(
    node: TaskNodeView,
    lease: TaskLease,
    now: datetime,
) -> None:
    if (
        node.status is not TaskStatus.RUNNING
        or node.owner != lease.owner
        or node.fence != lease.fence
        or node.lease_expires_at is None
        or node.lease_expires_at <= now
    ):
        raise AIError(ErrorCode.TASK_FENCE_STALE)

def _validate_task_lease_scope(lease: TaskLease, tenant_id: str) -> None:
    if lease.tenant_id != tenant_id:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
