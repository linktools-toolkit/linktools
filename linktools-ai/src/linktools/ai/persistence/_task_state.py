#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure Task durable-state status helpers."""

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import datetime

from ..core import TERMINAL_TASK_STATUSES, TaskStatus
from ..errors import AIError, ErrorCode
from ..task import TaskGraphView, TaskNode, TaskNodeView
from ._task_summary import _TaskSummary


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_canonical_graph_status(status: TaskStatus) -> None:
    if status in {TaskStatus.READY, TaskStatus.WAITING}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state", "reason": "noncanonical_graph_status"},
        )


def _isolated_graph_status(
    nodes: tuple[TaskNodeView, ...],
    definitions: tuple[TaskNode, ...],
) -> TaskStatus:
    failure_policies = {node.node_id: node.failure_policy for node in definitions}
    if set(failure_policies) != {node.node_id for node in nodes}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state", "reason": "failure_policy_nodes_mismatch"},
        )
    return _aggregate_graph_status(nodes, failure_policies)


def _aggregate_graph_status(
    nodes: tuple[TaskNodeView, ...],
    failure_policies: Mapping[str, str],
) -> TaskStatus:
    return _TaskSummary.from_states(nodes, failure_policies).status()


def _effective_graph_status(
    graph: TaskGraphView,
    nodes: tuple[TaskNodeView, ...],
    definitions: tuple[TaskNode, ...] | None = None,
) -> TaskStatus:
    isolated = _isolated_graph_status(
        nodes,
        graph.nodes if definitions is None else definitions,
    )
    return _apply_graph_cancellation(graph.status, isolated, (node.status for node in nodes))


def _apply_graph_cancellation(
    header_status: TaskStatus, isolated: TaskStatus, node_statuses: Iterable[TaskStatus],
) -> TaskStatus:
    if isolated is TaskStatus.RECOVERY_REQUIRED:
        return isolated
    if header_status is TaskStatus.CANCELLED:
        statuses = set(node_statuses)
        if (
            all(
                status in TERMINAL_TASK_STATUSES
                for status in statuses
            )
            and TaskStatus.CANCELLED in statuses
        ):
            return TaskStatus.CANCELLED
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state", "reason": "unsupported_graph_status"},
        )
    return isolated


def _reconciled_task_nodes(
    nodes: tuple[TaskNodeView, ...],
    *,
    definitions: Mapping[str, TaskNode],
    now: datetime | None = None,
) -> tuple[TaskNodeView, ...]:
    values = {node.node_id: node for node in nodes}
    if len(values) != len(nodes) or set(definitions) != set(values):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state_store", "reason": "node_state_and_definition_id_sets_differ"},
        )
    indegree = {node.node_id: len(node.dependencies) for node in nodes}
    dependents: dict[str, list[str]] = {node.node_id: [] for node in nodes}
    for node in nodes:
        for dependency in node.dependencies:
            if dependency not in values:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_dependency_node_missing"},
                )
            dependents[dependency].append(node.node_id)
    ready = [node_id for node_id, degree in indegree.items() if degree == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node_id = heapq.heappop(ready)
        order.append(node_id)
        for dependent in dependents[node_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, dependent)
    if len(order) != len(nodes):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state_store", "reason": "graph_topological_order_incomplete"},
        )
    for node_id in order:
        node = values[node_id]
        if node.status is TaskStatus.RUNNING and (
            node.owner is None
            or node.fence < 1
            or node.lease_expires_at is None
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "running_node_missing_valid_lease"},
            )
        if (
            now is not None
            and node.status is TaskStatus.RUNNING
            and node.lease_expires_at is not None
            and node.lease_expires_at <= now
        ):
            node = replace(
                node,
                status=TaskStatus.READY,
                owner=None,
                lease_expires_at=None,
                next_attempt_at=None,
                occupies_concurrency=False,
            )
            values[node_id] = node
        if (
            node.status in TERMINAL_TASK_STATUSES
            or node.status is TaskStatus.RECOVERY_REQUIRED
            or node.execution_id is not None
        ):
            continue
        definition = definitions.get(node_id)
        if definition is None or definition.dependencies != node.dependencies:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "task_node_definition_missing_or_dependency_mismatch"},
            )
        dependency_state = {
            dependency: values[dependency].status
            for dependency in definition.dependencies
        }
        dependency_status = definition.dependency_status(dependency_state)
        if dependency_status is TaskStatus.BLOCKED:
            values[node_id] = replace(
                node,
                status=TaskStatus.BLOCKED,
                error_code=ErrorCode.TASK_DEPENDENCY_FAILED.value,
                error_digest=None,
            )
        elif dependency_status is TaskStatus.READY and node.status is TaskStatus.PENDING:
            values[node_id] = replace(node, status=TaskStatus.READY)
        elif dependency_status is TaskStatus.PENDING and node.status is TaskStatus.READY:
            values[node_id] = replace(node, status=TaskStatus.PENDING)
    return tuple(values[node.node_id] for node in nodes)
