#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Result pages retain authorization and the graph event boundary."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from linktools.ai.core import AuthorizationAction, Principal, ResourceRef, TaskStatus, TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.task import Task, TaskExpander, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine


_PRINCIPAL = Principal("operator", "tenant", "service")


@pytest.mark.asyncio
async def test_result_page_rejects_interleaved_expansion_and_stale_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def expand_when_released(_context):
        entered.set()
        await release.wait()
        return None

    async def output(_context):
        return {"status": "done"}

    source = Task("page.source", expand_when_released, effect_policy="none")
    child = Task("page.child", output, effect_policy="none")
    expansion = TaskExpander("page.expand", lambda _: (TaskNode("added", task=child),))
    graph = TaskGraph("page-expand", (
        TaskNode("a", task=source, expander=expansion),
        TaskNode("b", task=child, dependencies=("a",)),
    ))
    async with Persistence.open(
        "replay-page", tenant_id="tenant", storage=PersistenceStorage.sqlite(tmp_path / "graph.sqlite"),
    ) as persistence, TaskEngine.open(source, child, expansion, persistence=persistence) as engine:
        run = await engine.start(graph, principal=_PRINCIPAL, idempotency_key="page-expansion")
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            repo = persistence.task.tasks
            # Settle the graph projection before taking the pre-expansion cursor.
            await repo.scheduler_state(graph.graph_id, tenant_id=_PRINCIPAL.tenant_id)
            prior_page = await run.results(limit=1)
            assert prior_page.next_cursor is not None
            original = repo.get_node_states

            async def read_and_expand(graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str):
                states = await original(graph_id, node_ids, tenant_id=tenant_id)
                release.set()
                completed = (await run.wait(timeout_seconds=10)).result
                assert completed.wait_status is TaskStatus.SUCCEEDED
                return states

            with monkeypatch.context() as patch:
                patch.setattr(repo, "get_node_states", read_and_expand)
                with pytest.raises(AIError) as error:
                    await run.results(limit=1)
            assert error.value.code is ErrorCode.STORAGE_CONFLICT

            with pytest.raises(AIError) as error:
                await run.results(cursor=prior_page.next_cursor, limit=1)
            assert error.value.code is ErrorCode.CURSOR_INVALID
            final = await run.results(include_content=True)
            assert [item.node_id for item in final.items] == ["a", "added", "b"]
            assert [item.output for item in final.items] == [None, {"status": "done"}, {"status": "done"}]
        finally:
            release.set()


class _RevocablePolicy(TenantAuthorizationPolicy):
    revoked = False

    async def authorize(
        self, principal: Principal, action: AuthorizationAction, resource: ResourceRef,
    ) -> None:
        await super().authorize(principal, action, resource)
        if self.revoked and action is AuthorizationAction.TASK_READ:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)


@pytest.mark.asyncio
async def test_result_page_reauthorizes_after_reading_node_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def output(_context):
        return None

    policy = _RevocablePolicy()
    task = Task("page.output", output, effect_policy="none")
    graph = TaskGraph("page-revocation", (TaskNode("node", task=task),))
    async with Persistence.open(
        "replay-page", tenant_id="tenant", storage=PersistenceStorage.sqlite(tmp_path / "graph.sqlite"),
    ) as persistence, TaskEngine.open(task, persistence=persistence, authorization=policy) as engine:
        run = await engine.start(graph, principal=_PRINCIPAL, idempotency_key="page-revocation")
        assert (await run.wait(timeout_seconds=10)).result.wait_status is TaskStatus.SUCCEEDED
        repo = persistence.task.tasks
        original = repo.get_node_states

        async def read_and_revoke(graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str):
            states = await original(graph_id, node_ids, tenant_id=tenant_id)
            policy.revoked = True
            return states

        monkeypatch.setattr(repo, "get_node_states", read_and_revoke)
        with pytest.raises(AIError) as error:
            await run.results()
        assert error.value.code is ErrorCode.AUTHORIZATION_DENIED


@pytest.mark.asyncio
async def test_result_page_rejects_invalid_event_head_at_final_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def output(_context):
        return None

    task = Task("page.output", output, effect_policy="none")
    graph = TaskGraph("page-event-head", (TaskNode("node", task=task),))
    async with Persistence.open(
        "replay-page", tenant_id="tenant", storage=PersistenceStorage.sqlite(tmp_path / "graph.sqlite"),
    ) as persistence, TaskEngine.open(task, persistence=persistence) as engine:
        run = await engine.start(graph, principal=_PRINCIPAL, idempotency_key="page-event-head")
        assert (await run.wait(timeout_seconds=10)).result.wait_status is TaskStatus.SUCCEEDED
        repo = persistence.task.tasks
        original = repo.get_node_states

        async def read_then_corrupt_event_head(graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str):
            states = await original(graph_id, node_ids, tenant_id=tenant_id)

            async def corrupt(transaction):
                record = await transaction.get_record(repo._graph_key(graph_id))
                assert record is not None
                assert await transaction.replace_record(
                    replace(
                        record,
                        data={**record.data, "task_event_head": False},
                        storage_revision=record.storage_revision + 1,
                    ),
                    expected_storage_revision=record.storage_revision,
                )

            await repo.state_store.mutate(corrupt)
            return states

        monkeypatch.setattr(repo, "get_node_states", read_then_corrupt_event_head)
        with pytest.raises(AIError) as error:
            await run.results()
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert error.value.safe_details["reason"] == "event_head_sequence_invalid"


@pytest.mark.asyncio
async def test_custom_graph_service_keeps_full_authorized_final_read(tmp_path: Path) -> None:
    async def output(_context):
        return {"status": "done"}

    task = Task("page.output", output, effect_policy="none")
    graph = TaskGraph("page-custom-service", (TaskNode("node", task=task),))
    async with Persistence.open(
        "replay-page", tenant_id="tenant", storage=PersistenceStorage.sqlite(tmp_path / "graph.sqlite"),
    ) as persistence, TaskEngine.open(task, persistence=persistence) as engine:
        run = await engine.start(graph, principal=_PRINCIPAL, idempotency_key="page-custom-service")
        assert (await run.wait(timeout_seconds=10)).result.wait_status is TaskStatus.SUCCEEDED
        calls: list[tuple[str, Principal]] = []

        class CustomGraphService:
            async def result_header(self, graph_id: str, *, principal: Principal) -> tuple[TaskGraph, int]:
                calls.append((graph_id, principal))
                return await run._graph.result_header(graph_id, principal=principal)

            async def result_node_states(self, graph_id: str, node_ids: tuple[str, ...], *, principal: Principal):
                return await run._graph.result_node_states(graph_id, node_ids, principal=principal)

        custom = replace(run, _graph=CustomGraphService())
        page = await custom.results(include_content=True)
        assert [item.output for item in page.items] == [{"status": "done"}]
        assert calls == [(graph.graph_id, _PRINCIPAL)] * 2
