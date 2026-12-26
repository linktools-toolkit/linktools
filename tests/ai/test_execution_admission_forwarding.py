#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Admission owns one call and its lifetime on each execution start route."""

import asyncio

import pytest

from linktools.ai.core import ExecutionLineageKind, Principal
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ExecutionHandle, ExecutionRequest
from linktools.ai.runtime._execution import DefaultExecutionService, _ExecutionStartLineage


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ("standalone", "session", "native", "graph", "conflict"))
@pytest.mark.parametrize("cancel", (False, True))
async def test_execution_start_preserves_route_and_admission_lifetime(route: str, cancel: bool) -> None:
    service = object.__new__(DefaultExecutionService)
    service._admission_tasks = set()
    service._session_locks = {}
    service._session_locks_guard = asyncio.Lock()

    request = ExecutionRequest(
        user_prompt="fixture", principal=Principal("operator", "tenant"), idempotency_key="request",
        memory_scope=None, mode="run", planning=False, thinking=None,
    )
    session_id = "session" if route in {"session", "conflict"} else None
    graph_task = ("graph-session", {}, object(), object()) if route == "graph" else None
    native_parent = object() if route in {"native", "conflict"} else None
    common = {
        "session_id": session_id, "session_agent_id": "agent" if session_id else None, "session": None,
        "lineage": _ExecutionStartLineage(
            kind=ExecutionLineageKind.RUN, previous_execution_id="prior", fork_base_execution_id="base",
            parent_execution_id="parent", root_execution_id="root", parent_invocation_id="invocation",
        ),
        "conversation_agent_run_id": "conversation", "parent_producer_generation": 1,
        "scope": "execution.run", "prepare_local_stream": True,
        "dependency_hold_id": "dependency", "binding_contract": None, "resolved_binding": None,
        "requires_task_invocation_capture": route == "graph", "budget_scope_id": "budget", "start_read": None,
    }
    events = []
    entered = asyncio.Event()

    async def deliver() -> None:
        assert not service._admission_tasks
        assert not service._session_locks
        events.append("metric")

    async def start_unlocked(binding_digest, forwarded_request, **kwargs):
        assert binding_digest == "a" * 64 and forwarded_request is request
        assert len(service._admission_tasks) == 1
        if session_id is not None:
            assert service._session_locks[("tenant", session_id)].lock.locked()
            assert "graph_task" not in kwargs and "_native_parent" not in kwargs
        else:
            assert not service._session_locks
            assert kwargs.pop("graph_task") is graph_task
            assert kwargs.pop("_native_parent") is native_parent
        capture_metric = kwargs.pop("capture_metric")
        assert kwargs == common
        capture_metric(deliver)
        events.append("admission")
        entered.set()
        if cancel:
            await asyncio.Future()
        return ExecutionHandle("execution")

    service._start_unlocked = start_unlocked
    task = asyncio.create_task(service._start(
        "a" * 64, request, **common, graph_task=graph_task, _native_parent=native_parent,
    ))
    if route == "conflict":
        with pytest.raises(AIError) as rejected:
            await task
        assert rejected.value.code is ErrorCode.STORAGE_OWNER_MISMATCH
        assert not events
    else:
        await asyncio.wait_for(entered.wait(), 2)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == ExecutionHandle("execution")
        assert events == ["admission", "metric"]
    assert not service._admission_tasks
    assert not service._session_locks
