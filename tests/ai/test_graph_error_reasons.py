#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph failure boundaries retain safe context without exposing raw causes."""

import hashlib
from dataclasses import asdict

import pytest

from linktools.ai.core import TaskStatus, TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.task import DefaultTaskGraphService, RecoverGraphRequest, Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from .test_task_recovery_service import _Launcher, _recovery_graph


@pytest.mark.asyncio
async def test_graph_start_retains_commit_failure_details(monkeypatch, caplog) -> None:
    async def execute(context):
        return "done"

    definition = Task("execute", execute, effect_policy="none")
    async with Persistence.open("graph-failure", storage=PersistenceStorage.in_memory()) as state, TaskEngine.open(
        definition, persistence=state,
    ) as engine:
        submission = await engine.prepare_submission(
            TaskGraph("graph", (TaskNode("node", task=definition),)), idempotency_key="start",
        )
        failure = AIError(
            ErrorCode.STORAGE_COMMIT_UNKNOWN, "private handoff detail",
            safe_details={"reason": "commit_readback_unavailable"},
            operation_id="admission-op", retryable=True,
        )

        cause = TimeoutError("private readback detail")

        async def unavailable(_submission):
            raise failure from cause

        with monkeypatch.context() as patch:
            patch.setattr(state.task.admissions, "admit_prepared", unavailable)
            with pytest.raises(AIError) as caught:
                await engine.start_prepared(submission)
        actual = caught.value
        assert actual is failure
        assert actual.__cause__ is cause
        assert actual.safe_details == {"reason": "commit_readback_unavailable"}
        assert "Graph admission unconfirmed:" in caplog.text
        assert "graph='graph' operation_id='admission-op' code=STORAGE_COMMIT_UNKNOWN cause_type=TimeoutError" in caplog.text
        assert "private " not in caplog.text
        assert "private handoff detail" not in str(asdict(actual.to_safe_error(operation_id="admission-op")))
        assert await state.task.admissions.get("graph", tenant_id=state.tenant_id) is None
        result = await engine.start_prepared(submission)
        assert result.admitted


@pytest.mark.asyncio
async def test_task_artifact_readback_reports_both_failures(monkeypatch) -> None:
    async with Persistence.open("artifact-failure", storage=PersistenceStorage.in_memory()) as state:
        records = state.artifact.records
        write_error = AIError(
            ErrorCode.STORAGE_COMMIT_UNKNOWN, "private write message",
            safe_details={"reason": "commit_unconfirmed"},
        )
        read_error = AIError(
            ErrorCode.STORAGE_UNAVAILABLE, "private read message",
            safe_details={"reason": "connection_timeout"},
        )
        put, get = records.put_metadata, records.get_metadata
        write_attempted = False

        async def uncertain(record):
            nonlocal write_attempted
            await put(record)
            write_attempted = True
            raise write_error

        async def unavailable(*args, **kwargs):
            if write_attempted:
                raise read_error
            return await get(*args, **kwargs)

        monkeypatch.setattr(records, "put_metadata", uncertain)
        monkeypatch.setattr(records, "get_metadata", unavailable)

        async def execute(context):
            data = b"artifact"

            async def chunks():
                yield data

            assert context.artifacts is not None
            with pytest.raises(AIError) as caught:
                await context.artifacts.publish(
                    "report", chunks(), mime_type="text/plain", expected_size=len(data),
                    expected_digest=hashlib.sha256(data).hexdigest(),
                )
            actual = caught.value
            assert actual.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
            assert actual.__cause__ is read_error
            assert actual.safe_details == {
                "phase": "task_artifact_publication",
                "reason": "metadata_readback_unavailable",
                "write_code": ErrorCode.STORAGE_COMMIT_UNKNOWN.value,
                "readback_code": ErrorCode.STORAGE_UNAVAILABLE.value,
                "write_details": write_error.safe_details,
                "readback_details": read_error.safe_details,
            }
            assert "private " not in str(asdict(actual.to_safe_error(operation_id="artifact-op")))
            return "done"

        definition = Task("execute", execute, effect_policy="none")
        async with TaskEngine.open(definition, persistence=state) as engine:
            graph = TaskGraph("graph", (TaskNode("node", task=definition),))
            run = await engine.start(graph, idempotency_key="start")
            result = await run.wait(timeout_seconds=10)
            assert result.result.status is TaskStatus.SUCCEEDED



@pytest.mark.asyncio
async def test_graph_recovery_reports_unsettled_state(monkeypatch) -> None:
    async with Persistence.open("graph-recovery-error", storage=PersistenceStorage.in_memory(),
                                tenant_id="tenant") as state:
        request = await _recovery_graph(state, "graph")
        repository = state.task.tasks
        service = DefaultTaskGraphService(state.task, TenantAuthorizationPolicy("tenant"), _Launcher())
        original = await repository.get_graph("graph", tenant_id="tenant")
        assert original is not None and original.status is TaskStatus.RECOVERY_REQUIRED

        async def still_unsettled(*args, **kwargs):
            return original

        with monkeypatch.context() as patch:
            patch.setattr(repository, "recover_graph", still_unsettled)
            with pytest.raises(AIError) as caught:
                await service.recover("graph", RecoverGraphRequest(request.principal, "recover"))
        assert caught.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        assert caught.value.safe_details == {
            "phase": "graph_recovery", "reason": "graph_still_requires_recovery",
        }
        assert await repository.get_graph("graph", tenant_id="tenant") == original
