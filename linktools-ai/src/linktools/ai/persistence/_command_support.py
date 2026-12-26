#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared runtime command read and durable-result contracts."""

import asyncio
from collections.abc import Awaitable, Callable

from ..errors import AIError, ErrorCode
from ..session import SessionRecord
from .contracts import SessionRepository
from .durability import CommitObservation, DurableCommitState, run_durable_commit


async def load_command_session(repository: SessionRepository | None, session_id: str, *, tenant_id: str) -> SessionRecord | None:
    if repository is None:
        raise AIError(
            ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
            safe_details={"phase": "runtime_state_commands", "reason": "conversation_repository_missing"},
        )
    return await repository.state_store.read(
        lambda _transaction: repository.get(session_id, tenant_id=tenant_id)
    )


async def commit_or_raise(
    operation: Callable[[], Awaitable[object]],
    readback: Callable[[], Awaitable[CommitObservation[object]]],
    *, background_tasks: set[asyncio.Task[object]],
) -> None:
    result = await run_durable_commit(
        operation,
        readback,
        background_tasks=background_tasks,
    )
    if result.state is DurableCommitState.COMMITTED:
        if result.cancelled:
            raise asyncio.CancelledError
        return
    if result.state is DurableCommitState.NOT_COMMITTED:
        if result.error is not None:
            raise result.error
        raise AIError(ErrorCode.STORAGE_CONFLICT)
    if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            "durable command left partial state",
        ) from result.error
    raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "grouped_runtime_write"}) from result.error
