#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph inspection reads durable outcomes without fetching node definitions."""

import pytest

from linktools.ai.core import Principal, TaskStatus
from linktools.ai.errors import ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.state import _ReadOnlyStateTransaction
from linktools.ai.task import TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from ._task_test_helpers import admit_graph


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("outcome", ("isolate", "propagate", "cancel", "recover"))
async def test_inspection_reads_only_graph_and_node_state(tmp_path, monkeypatch, backend, outcome):
    storage = (
        PersistenceStorage.in_memory() if backend == "memory"
        else PersistenceStorage.sqlite(tmp_path / "state.db")
    )
    async with Persistence.open("inspect-graph", storage=storage, tenant_id="tenant") as persistence:
        async with TaskEngine.open(persistence=persistence) as engine:
            node = TaskNode(
                "node", input={"body": "large private input" * 4096},
                failure_policy="isolate" if outcome == "isolate" else "propagate",
            )
            await admit_graph(persistence, TaskGraph("graph", (node,)))
            repository = persistence.task.tasks
            list_records = _ReadOnlyStateTransaction.list_records

            async def read_state(transaction, query):
                assert query.kind != "task_node_definition", "inspection fetched the task body"
                return await list_records(transaction, query)

            async def inspect():
                with monkeypatch.context() as patch:
                    patch.setattr(_ReadOnlyStateTransaction, "list_records", read_state)
                    return await engine.inspect("graph", principal=Principal("test", "tenant"))

            pending = await inspect()
            assert pending.status is TaskStatus.PENDING and not pending.settled
            if outcome == "cancel":
                await repository.cancel_graph("graph", tenant_id="tenant")
            else:
                lease = await repository.claim("graph", "node", tenant_id="tenant", owner="worker", lease_seconds=30)
                running = await inspect()
                assert running.status is TaskStatus.RUNNING and not running.settled
                if outcome == "recover":
                    await repository.bind_execution(lease, tenant_id="tenant", execution_id="task-execution")
                    await repository.mark_recovery_required(
                        lease, tenant_id="tenant", error_code=ErrorCode.TOOL_EFFECT_UNKNOWN.value,
                        error_digest="b" * 64, safe_error_details={"reason": "test_recovery"},
                    )
                else:
                    await repository.fail(
                        lease, tenant_id="tenant", error_code=ErrorCode.TASK_NODE_FAILED.value,
                        error_digest="b" * 64, safe_error_details={"reason": "test_failure"},
                    )

            expected = await repository.graph_state("graph", tenant_id="tenant")
            current = await inspect()
            assert current.status is expected.status and current.event_seq == expected.event_seq
            assert current.settled is (outcome != "recover")
            assert current.node_states[0].status is expected.node_states[0].status
            assert current.node_states[0].execution_id == ("task-execution" if outcome == "recover" else None)
            assert current.node_states[0].error_code == expected.node_states[0].error_code
            assert current.node_states[0].safe_error_details == expected.node_states[0].safe_error_details
