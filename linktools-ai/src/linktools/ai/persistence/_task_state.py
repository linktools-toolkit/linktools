#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure Task durable-state status helpers."""

from collections.abc import Mapping

from ..core import TaskStatus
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
    if isolated is TaskStatus.RECOVERY_REQUIRED:
        return isolated
    if graph.status is TaskStatus.CANCELLED:
        if (
            all(
                node.status
                in {
                    TaskStatus.SUCCEEDED,
                    TaskStatus.FAILED,
                    TaskStatus.BLOCKED,
                    TaskStatus.CANCELLED,
                }
                for node in nodes
            )
            and any(node.status is TaskStatus.CANCELLED for node in nodes)
        ):
            return TaskStatus.CANCELLED
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state", "reason": "unsupported_graph_status"},
        )
    return isolated
