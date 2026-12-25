#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Contract for pure durable task-state reconciliation."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from linktools.ai.core import TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence._task_state import _reconciled_task_nodes
from linktools.ai.task import TaskNode, TaskNodeView


def _state(node: TaskNode, status: TaskStatus = TaskStatus.PENDING) -> TaskNodeView:
    return TaskNodeView("reconcile", node.node_id, node.dependencies, status,
                        None, 0, None, None, None, None)


@pytest.mark.parametrize("parent_status,child_status,expected", (
    (TaskStatus.SUCCEEDED, TaskStatus.PENDING, TaskStatus.READY),
    (TaskStatus.FAILED, TaskStatus.PENDING, TaskStatus.BLOCKED),
    (TaskStatus.PENDING, TaskStatus.READY, TaskStatus.PENDING),
))
def test_dependency_reconciliation_preserves_state_order(
    parent_status: TaskStatus, child_status: TaskStatus, expected: TaskStatus,
) -> None:
    parent = TaskNode("parent")
    child = TaskNode("child", ("parent",))
    grandchild = TaskNode("grandchild", ("child",))
    definitions = {node.node_id: node for node in (parent, child, grandchild)}
    # Deliberately not topologically sorted; returned sequence remains in caller order.
    states = (_state(grandchild), _state(child, child_status), _state(parent, parent_status))
    reconciled = _reconciled_task_nodes(states, definitions=definitions)
    assert tuple(node.node_id for node in reconciled) == tuple(node.node_id for node in states)
    assert reconciled[1].status is expected
    if expected is TaskStatus.BLOCKED:
        for node in reconciled[:2]:
            assert node.status is TaskStatus.BLOCKED
            assert node.error_code == ErrorCode.TASK_DEPENDENCY_FAILED.value
            assert node.error_digest is None
    else:
        assert reconciled[0].status is TaskStatus.PENDING
    assert states[1].status is child_status


def test_reconciliation_preserves_lease_and_recovery_boundaries() -> None:
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    expired = TaskNode("expired")
    live = TaskNode("live")
    recovering = TaskNode("recovering")
    blocked_by_recovery = TaskNode("pending", ("recovering",))
    definitions = {node.node_id: node for node in (expired, live, recovering, blocked_by_recovery)}
    expired_state = replace(_state(expired, TaskStatus.RUNNING), owner="worker", fence=3,
                            lease_expires_at=now)
    live_state = replace(_state(live, TaskStatus.RUNNING), owner="worker", fence=4,
                         lease_expires_at=now + timedelta(seconds=1))
    recovery_state = replace(_state(recovering), status=TaskStatus.RECOVERY_REQUIRED,
                             fence=5, error_code=ErrorCode.STORAGE_RECOVERY_REQUIRED.value,
                             error_digest="a" * 64, execution_id="execution")
    pending_state = _state(blocked_by_recovery)
    before = (expired_state, live_state, recovery_state, pending_state)
    assert _reconciled_task_nodes(before, definitions=definitions) == before

    after = _reconciled_task_nodes(before, definitions=definitions, now=now)
    assert after[0] == replace(expired_state, status=TaskStatus.READY, owner=None, lease_expires_at=None)
    assert after[1:] == before[1:]


@pytest.mark.parametrize("case,reason", (
    ("duplicate", "node_state_and_definition_id_sets_differ"),
    ("dependency-missing", "graph_dependency_node_missing"),
    ("cycle", "graph_topological_order_incomplete"),
    ("invalid-lease", "running_node_missing_valid_lease"),
    ("dependency-mismatch", "task_node_definition_missing_or_dependency_mismatch"),
))
def test_reconciliation_rejects_incomplete_or_inconsistent_states(case: str, reason: str) -> None:
    first = TaskNode("first")
    second = TaskNode("second", ("first",))
    definitions = {node.node_id: node for node in (first, second)}
    states = (_state(first), _state(second))
    if case == "duplicate":
        states = (states[0], states[0])
    elif case == "dependency-missing":
        states = (states[0], replace(states[1], dependencies=("missing",)))
    elif case == "cycle":
        states = (replace(states[0], dependencies=("second",)), states[1])
    elif case == "invalid-lease":
        states = (replace(states[0], status=TaskStatus.RUNNING), states[1])
    else:
        assert case == "dependency-mismatch"
        states = (states[0], replace(states[1], dependencies=()))

    with pytest.raises(AIError) as raised:
        _reconciled_task_nodes(states, definitions=definitions)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {"phase": "task_state_store", "reason": reason}
