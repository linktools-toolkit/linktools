#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task graph terminal result and expansion commands."""

from collections.abc import Mapping
from dataclasses import replace
from ..core import (
    JsonValue,
    TERMINAL_TASK_STATUSES,
    TaskStatus,
)
from ..errors import AIError, ErrorCode
from ..task import (
    TaskGraph,
    TaskGraphLimits,
    TaskGraphView,
    TaskLease,
    TaskNode,
    TaskNodeView,
    TaskResultRecord,
    TaskTerminalRecord,
)
from .repositories import projected_record
from .state import (
    RecordReplacement,
    StateTransaction,
)
from ._task_events import (
    _TaskEventAppendConflict,
    _TaskEventState,
    _append_task_events,
    _task_event_head,
    _with_task_event_head,
    _task_completion_event_drafts,
)
from ._task_summary import _TaskSummary
from ._task_repository_contracts import (
    _COMMIT_READBACK_CODES,
    _require_live_task_lease,
    _resolve_task_execution_id,
    _validate_task_lease_scope,
)
from ._task_state import (
    _aggregate_graph_status,
    _is_sha256,
    _require_canonical_graph_status,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._task_repository import TaskRepositoryImpl

def _expansion_error(
    graph_id: str,
    source_node_id: str,
    reason: str,
    *,
    conflict: str | None = None,
) -> AIError:
    details: dict[str, object] = {
        "phase": "task_graph_expansion",
        "reason": reason,
        "graph_id": graph_id,
        "source_node_id": source_node_id,
    }
    if conflict is not None:
        details["conflict"] = conflict
    return AIError(ErrorCode.TASK_DAG_INVALID, safe_details=details)


def _validate_expansion(
    graph: TaskGraph,
    source_node_id: str,
    expanded_nodes: tuple[TaskNode, ...],
    limits: TaskGraphLimits,
) -> tuple[TaskNode, ...]:
    source = next(
        (node for node in graph.nodes if node.node_id == source_node_id),
        None,
    )
    if source is None:
        raise _expansion_error(graph.graph_id, source_node_id, "source_missing")
    if source.expander is None and expanded_nodes:
        raise _expansion_error(
            graph.graph_id,
            source_node_id,
            "source_has_no_expander",
        )
    existing_ids = {node.node_id for node in graph.nodes}
    expanded_ids = tuple(node.node_id for node in expanded_nodes)
    if len(set(expanded_ids)) != len(expanded_ids):
        raise _expansion_error(
            graph.graph_id,
            source_node_id,
            "duplicate_node_id",
        )
    conflict = next(
        (node_id for node_id in expanded_ids if node_id in existing_ids),
        None,
    )
    if conflict is not None:
        raise _expansion_error(
            graph.graph_id,
            source_node_id,
            "node_id_conflict",
            conflict=conflict,
        )
    all_ids = existing_ids.union(expanded_ids)
    for node in expanded_nodes:
        missing = next(
            (dependency for dependency in node.dependencies if dependency not in all_ids),
            None,
        )
        if missing is not None:
            raise _expansion_error(
                graph.graph_id,
                source_node_id,
                "dependency_unknown",
                conflict=missing,
            )
    ordered = tuple(sorted(expanded_nodes, key=lambda node: node.node_id))
    try:
        TaskGraph(graph.graph_id, (*graph.nodes, *ordered)).validate_limits(limits)
    except AIError as error:
        reason = str(error.safe_details.get("reason", "limits_exceeded"))
        raise _expansion_error(
            graph.graph_id,
            source_node_id,
            reason,
        ) from error
    return ordered


def _terminal_target(
    lease: TaskLease | None,
    tenant_id: str,
    graph_id: str | None,
    node_id: str | None,
    reason: str,
) -> tuple[str, str]:
    if lease is None:
        if (
            not isinstance(graph_id, str)
            or not graph_id.strip()
            or not isinstance(node_id, str)
            or not node_id.strip()
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        return graph_id, node_id
    _validate_task_lease_scope(lease, tenant_id)
    if graph_id is not None and graph_id != lease.graph_id:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state_store", "reason": f"{reason}_graph_differs_from_lease"},
        )
    if node_id is not None and node_id != lease.node_id:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "task_state_store", "reason": f"{reason}_node_differs_from_lease"},
        )
    return lease.graph_id, lease.node_id


def _project_completed_graph(
    before: _TaskEventState,
    source_value: TaskNodeView,
    added: tuple[TaskNode, ...],
) -> tuple[tuple[TaskNode, ...], dict[str, TaskNodeView]]:
    next_nodes = tuple(
        sorted((*before.graph.nodes, *added), key=lambda value: value.node_id)
    )
    state_by_id = {
        value.node_id: value for value in before.node_states
    }
    state_by_id[source_value.node_id] = source_value
    added_ids = {value.node_id for value in added}
    definitions_by_id = {value.node_id: value for value in next_nodes}
    for added_node_id in (
        TaskGraph(before.graph.graph_id, next_nodes).topological_order() if added else ()
    ):
        if added_node_id not in added_ids:
            continue
        value = definitions_by_id[added_node_id]
        dependency_status = value.dependency_status(
            {
                dependency: state_by_id[dependency].status
                for dependency in value.dependencies
            }
        )
        initial_status = (
            TaskStatus.PENDING
            if value.dependencies
            else dependency_status
        )
        state_by_id[added_node_id] = TaskNodeView(
            before.graph.graph_id,
            value.node_id,
            value.dependencies,
            initial_status,
            None,
            0,
            None,
            None,
            ErrorCode.TASK_DEPENDENCY_FAILED.value
            if initial_status is TaskStatus.BLOCKED
            else None,
            None,
        )
    return next_nodes, state_by_id


class _TaskGraphResultCommands:
    """Own completion, failure and expansion publication in the task repository."""

    def __init__(self, repository: "TaskRepositoryImpl") -> None:
        self._repository = repository

    async def complete(
        self,
        lease: TaskLease | None,
        *,
        tenant_id: str,
        execution_id: str | None,
        result_digest: str,
        graph_id: str | None = None,
        node_id: str | None = None,
        expanded_nodes: tuple[TaskNode, ...] = (),
        expected_fence: int | None = None,
    ) -> TaskTerminalRecord:
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not _is_sha256(result_digest):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        target_graph_id, target_node_id = _terminal_target(lease, tenant_id, graph_id, node_id, "completion")
        try:
            expanded = tuple(expanded_nodes)
        except TypeError as error:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
        if any(not isinstance(node, TaskNode) for node in expanded):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskTerminalRecord:
            graph_key = self._repository._graph_key(target_graph_id)
            node_key = self._repository._state_key(target_graph_id, target_node_id)
            result_key = self._repository._result_key(target_graph_id, target_node_id)
            records = await transaction.get_records(
                (
                    graph_key, node_key, result_key,
                    self._repository._definition_key(target_graph_id, target_node_id),
                ),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._repository._validate_graph_record(graph_record, target_graph_id)
            self._repository._validate_state_record(node_record, target_graph_id, target_node_id)
            summary = _TaskSummary.read(graph_record)
            if expanded:
                before = await self._repository._event_state_in_transaction(
                    transaction, target_graph_id,
                )
            elif summary is not None:
                definition_record = records.get(self._repository._definition_key(target_graph_id, target_node_id))
                if definition_record is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "completion_target_node_definition_missing"},
                    )
                self._repository._validate_definition_record(definition_record, target_graph_id, target_node_id)
                definition = await self._repository._decode(definition_record, TaskNode)
                header = await self._repository._decode(graph_record, TaskGraphView)
                _require_canonical_graph_status(header.status)
                target = replace(await self._repository._decode(node_record, TaskNodeView), dependencies=definition.dependencies)
                if header.graph_id != target_graph_id or target.graph_id != target_graph_id or target.node_id != target_node_id or definition.node_id != target_node_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "completion_graph_or_node_identity_mismatch"},
                    )
                before = _TaskEventState(replace(header, nodes=(definition,)), (target,))
            else:
                before = await self._repository._terminal_state_in_transaction(
                    transaction, graph_record, target_graph_id, target_node_id,
                )
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            node = next(
                (
                    value
                    for value in before.node_states
                    if value.node_id == target_node_id
                ),
                None,
            )
            if node is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            current_result_record = records.get(result_key)
            current_result: TaskResultRecord | None = None
            if current_result_record is not None:
                self._repository._validate_result_record(
                    current_result_record,
                    target_graph_id,
                    target_node_id,
                )
                current_result = await self._repository._decode(
                    current_result_record,
                    TaskResultRecord,
                )
                if (
                    current_result.graph_id != target_graph_id
                    or current_result.node_id != target_node_id
                    or current_result.result_digest != node.result_digest
                    or current_result.execution_id != node.execution_id
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "existing_terminal_result_differs_from_node"},
                    )
            if node.status in TERMINAL_TASK_STATUSES:
                if lease is not None and node.fence != lease.fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                if expected_fence is not None and node.fence != expected_fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                if node.status is not TaskStatus.SUCCEEDED:
                    raise AIError(ErrorCode.TASK_TERMINAL_CONFLICT)
                if node.result_digest != result_digest or (
                    execution_id is not None and node.execution_id != execution_id
                ):
                    raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
                if current_result is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "succeeded_node_result_missing"},
                    )
                if current_result.execution_id != node.execution_id:
                    raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
                if expanded:
                    source = next(
                        value
                        for value in before.graph.nodes
                        if value.node_id == target_node_id
                    )
                    if source.expander is None:
                        raise _expansion_error(
                            target_graph_id,
                            target_node_id,
                            "source_has_no_expander",
                        )
                return TaskTerminalRecord(
                    target_node_id,
                    None if lease is None else lease.owner,
                    node.fence,
                    TaskStatus.SUCCEEDED,
                    result_digest,
                    None,
                    None,
                    execution_id=node.execution_id,
                )
            now = await transaction.now()
            if lease is None:
                if node.status in {TaskStatus.WAITING, TaskStatus.READY}:
                    if (
                        node.execution_id is None
                        or execution_id != node.execution_id
                        or node.owner is not None
                        or node.lease_expires_at is not None
                        or (
                            node.status is TaskStatus.READY
                            and expected_fence is None
                        )
                        or (
                            expected_fence is not None
                            and node.fence != expected_fence
                        )
                    ):
                        raise AIError(ErrorCode.TASK_FENCE_STALE)
                elif node.status is TaskStatus.RUNNING and expected_fence is not None:
                    if (
                        node.execution_id is None
                        or execution_id != node.execution_id
                        or node.fence != expected_fence
                        or node.owner is None
                        or node.lease_expires_at is None
                    ):
                        raise AIError(ErrorCode.TASK_FENCE_STALE)
                elif node.status is TaskStatus.RECOVERY_REQUIRED:
                    if (
                        expected_fence != node.fence
                        or node.execution_id is None
                        or execution_id != node.execution_id
                    ):
                        raise AIError(ErrorCode.TASK_FENCE_STALE)
                else:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                resolved_execution_id = node.execution_id
            else:
                _require_live_task_lease(node, lease, now)
                resolved_execution_id = _resolve_task_execution_id(
                    node.execution_id,
                    execution_id,
                )
            added: tuple[TaskNode, ...] = ()
            if expanded:
                limits = await self._repository._graph_limits_in_transaction(
                    transaction,
                    target_graph_id,
                )
                added = _validate_expansion(
                    TaskGraph(target_graph_id, before.graph.nodes),
                    target_node_id,
                    expanded,
                    limits,
                )
            source_value = replace(
                node,
                status=TaskStatus.SUCCEEDED,
                owner=None,
                lease_expires_at=None,
                result_digest=result_digest,
                error_code=None,
                error_digest=None,
                execution_id=resolved_execution_id,
                next_attempt_at=None,
                occupies_concurrency=False,
            )
            next_nodes, state_by_id = _project_completed_graph(before, source_value, added)
            after_states = tuple(state_by_id.values())
            summary = (
                await self._repository._transition_summary_in_transaction(
                    transaction, graph_record, summary, node, source_value, next_nodes[0],
                )
                if summary is not None and not expanded
                else _TaskSummary.build(after_states, next_nodes)
            )
            after_status = summary.status()
            after = _TaskEventState(
                TaskGraphView(target_graph_id, after_status, next_nodes),
                after_states,
            )
            event_drafts = _task_completion_event_drafts(
                before,
                after,
                source_node_id=target_node_id,
                added_node_ids=tuple(value.node_id for value in added),
            )
            previous_sequence = _task_event_head(graph_record)
            graph_projection = summary.attach(projected_record(
                self._repository, graph_record, replace(before.graph, status=after_status),
            ))
            if not await transaction.replace_record(
                _with_task_event_head(graph_projection, previous_sequence + len(event_drafts)),
                expected_storage_revision=graph_record.storage_revision,
            ):
                raise _TaskEventAppendConflict()
            if expanded:
                previous_summary = _TaskSummary.read(graph_record)
                if previous_summary is not None:
                    previous_summary.validate(before.node_states, before.graph.nodes)
            replacements: list[RecordReplacement] = []
            if current_result is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "task_result_exists_before_completion"},
                )
            if resolved_execution_id is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "task_execution_id_missing_at_completion"},
                )
            result_to_insert = TaskResultRecord(
                target_graph_id,
                target_node_id,
                result_digest,
                execution_id=resolved_execution_id,
            )
            if added:
                await transaction.insert_records(
                    tuple(
                        record
                        for value in added
                        for record in (
                            self._repository._stored(
                                "task_node_definition",
                                (target_graph_id, value.node_id),
                                value,
                                parent=self._repository._definition_parent(target_graph_id),
                            ),
                            self._repository._stored(
                                "task_node_state",
                                (target_graph_id, value.node_id),
                                state_by_id[value.node_id],
                                parent=self._repository._state_parent(target_graph_id),
                                state=state_by_id[value.node_id].status.value,
                            ),
                        )
                    )
                )
            await transaction.insert_record(
                self._repository._stored(
                    "task_result",
                    (target_graph_id, target_node_id),
                    result_to_insert,
                    scope=self._repository._result_scope(target_graph_id),
                    parent=self._repository._result_parent(target_graph_id),
                )
            )
            replacements.append(await self._repository._node_replacement(node, source_value, node_record))
            await transaction.replace_records(tuple(replacements))
            await _append_task_events(
                transaction,
                namespace=self._repository._namespace,
                tenant_id=self._repository._tenant_id,
                domain=self._repository._domain.value,
                graph_id=target_graph_id,
                graph_key=graph_key,
                drafts=event_drafts,
                previous_sequence=previous_sequence,
            )
            return TaskTerminalRecord(
                target_node_id,
                None if lease is None else lease.owner,
                source_value.fence,
                TaskStatus.SUCCEEDED,
                result_digest,
                None,
                None,
                execution_id=resolved_execution_id,
            )

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            if lease is None:
                current = await self._repository._node(target_graph_id, target_node_id, tenant_id)
                if (
                    current.status is TaskStatus.SUCCEEDED
                    and current.result_digest == result_digest
                    and current.execution_id == execution_id
                ):
                    return TaskTerminalRecord(
                        target_node_id,
                        None,
                        current.fence,
                        TaskStatus.SUCCEEDED,
                        result_digest,
                        None,
                        None,
                        execution_id=current.execution_id,
                    )
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={
                            "phase": "task_terminal_commit",
                            "graph_id": target_graph_id,
                            "node_id": target_node_id,
                        },
                    ) from error
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error
            return await self._repository._classify_terminal_readback(
                lease,
                tenant_id=tenant_id,
                status=TaskStatus.SUCCEEDED,
                execution_id=execution_id,
                result_digest=result_digest,
                error_code=None,
                error_digest=None,
                error_origin=None,
                safe_error_details={},
                conflict=error,
            )

    async def fail(
        self,
        lease: TaskLease | None,
        *,
        tenant_id: str,
        error_code: str,
        error_digest: str,
        error_origin: str = "node",
        safe_error_details: Mapping[str, JsonValue] | None = None,
        execution_id: str | None = None,
        graph_id: str | None = None,
        node_id: str | None = None,
        expected_fence: int | None = None,
    ) -> TaskTerminalRecord:
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if expected_fence is not None and (
            isinstance(expected_fence, bool)
            or not isinstance(expected_fence, int)
            or expected_fence < 1
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if error_origin not in {"node", "execution"}:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        details = {} if safe_error_details is None else dict(safe_error_details)
        if error_origin == "execution" and details:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        target_graph_id, target_node_id = _terminal_target(lease, tenant_id, graph_id, node_id, "failed")

        async def mutate(transaction: StateTransaction) -> TaskTerminalRecord:
            graph_key = self._repository._graph_key(target_graph_id)
            node_key = self._repository._state_key(target_graph_id, target_node_id)
            records = await transaction.get_records(
                (graph_key, node_key, self._repository._definition_key(target_graph_id, target_node_id)),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._repository._validate_graph_record(graph_record, target_graph_id)
            self._repository._validate_state_record(node_record, target_graph_id, target_node_id)
            before = await self._repository._terminal_state_in_transaction(
                transaction, graph_record, target_graph_id, target_node_id,
            )
            node = next(
                (
                    value
                    for value in before.node_states
                    if value.node_id == target_node_id
                ),
                None,
            )
            if node is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            if node.status in TERMINAL_TASK_STATUSES:
                if lease is not None and node.fence != lease.fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                if expected_fence is not None and node.fence != expected_fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                if node.status is not TaskStatus.FAILED:
                    raise AIError(ErrorCode.TASK_TERMINAL_CONFLICT)
                if (
                    node.error_code != error_code
                    or node.error_digest != error_digest
                    or node.error_origin != error_origin
                    or dict(node.safe_error_details) != details
                    or (execution_id is not None and node.execution_id != execution_id)
                ):
                    raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
                return TaskTerminalRecord(
                    target_node_id,
                    None if lease is None else lease.owner,
                    node.fence,
                    TaskStatus.FAILED,
                    None,
                    error_code,
                    error_digest,
                    execution_id=node.execution_id,
                )
            now = await transaction.now()
            if lease is None:
                if expected_fence is None:
                    if (
                        node.status is not TaskStatus.WAITING
                        or node.execution_id is None
                        or execution_id != node.execution_id
                        or node.owner is not None
                        or node.lease_expires_at is not None
                    ):
                        raise AIError(ErrorCode.TASK_FENCE_STALE)
                elif (
                    node.status not in {
                        TaskStatus.WAITING,
                        TaskStatus.READY,
                        TaskStatus.RUNNING,
                        TaskStatus.RECOVERY_REQUIRED,
                    }
                    or node.fence != expected_fence
                    or node.execution_id is None
                    or execution_id != node.execution_id
                    or (
                        node.status is not TaskStatus.RUNNING
                        and (
                            node.owner is not None
                            or node.lease_expires_at is not None
                        )
                    )
                    or (
                        node.status is TaskStatus.RUNNING
                        and (
                            node.owner is None
                            or node.lease_expires_at is None
                        )
                    )
                ):
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                resolved_execution_id = node.execution_id
            else:
                _require_live_task_lease(node, lease, now)
                resolved_execution_id = _resolve_task_execution_id(
                    node.execution_id,
                    execution_id,
                )
            value = replace(
                node,
                status=TaskStatus.FAILED,
                owner=None,
                lease_expires_at=None,
                result_digest=None,
                error_code=error_code,
                error_digest=error_digest,
                execution_id=resolved_execution_id,
                error_origin=error_origin,
                safe_error_details=details,
                next_attempt_at=None,
                occupies_concurrency=False,
            )
            after_states = tuple(
                value if state.node_id == target_node_id else state
                for state in before.node_states
            )
            after_status = _aggregate_graph_status(
                after_states,
                {definition.node_id: definition.failure_policy for definition in before.graph.nodes},
            )
            after = _TaskEventState(
                TaskGraphView(target_graph_id, after_status, before.graph.nodes),
                after_states,
            )
            summary = _TaskSummary.build(after_states, before.graph.nodes)
            event_drafts = _task_completion_event_drafts(
                before, after, source_node_id=target_node_id, added_node_ids=(),
            )
            previous_sequence = _task_event_head(graph_record)
            graph_projection = summary.attach(projected_record(
                self._repository, graph_record, replace(before.graph, status=after_status),
            ))
            if not await transaction.replace_record(
                _with_task_event_head(graph_projection, previous_sequence + len(event_drafts)),
                expected_storage_revision=graph_record.storage_revision,
            ):
                raise _TaskEventAppendConflict()
            previous_summary = _TaskSummary.read(graph_record)
            if previous_summary is not None:
                previous_summary.validate(before.node_states, before.graph.nodes)
            node_replacement = await self._repository._node_replacement(node, value, node_record)
            await transaction.replace_records((node_replacement,))
            await _append_task_events(
                transaction,
                namespace=self._repository._namespace,
                tenant_id=self._repository._tenant_id,
                domain=self._repository._domain.value,
                graph_id=target_graph_id,
                graph_key=graph_key,
                drafts=event_drafts,
                previous_sequence=previous_sequence,
            )
            return TaskTerminalRecord(
                target_node_id,
                None if lease is None else lease.owner,
                value.fence,
                TaskStatus.FAILED,
                None,
                error_code,
                error_digest,
                execution_id=resolved_execution_id,
            )

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            if lease is None:
                current = await self._repository._node(target_graph_id, target_node_id, tenant_id)
                if (
                    current.status is TaskStatus.FAILED
                    and current.execution_id == execution_id
                    and current.error_code == error_code
                    and current.error_digest == error_digest
                    and current.error_origin == error_origin
                    and dict(current.safe_error_details) == details
                    and (
                        expected_fence is None
                        or current.fence == expected_fence
                    )
                ):
                    return TaskTerminalRecord(
                        target_node_id,
                        None,
                        current.fence,
                        TaskStatus.FAILED,
                        None,
                        error_code,
                        error_digest,
                        execution_id=current.execution_id,
                    )
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={
                            "phase": "task_terminal_commit",
                            "graph_id": target_graph_id,
                            "node_id": target_node_id,
                        },
                    ) from error
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error
            return await self._repository._classify_terminal_readback(
                lease,
                tenant_id=tenant_id,
                status=TaskStatus.FAILED,
                execution_id=execution_id,
                result_digest=None,
                error_code=error_code,
                error_digest=error_digest,
                error_origin=error_origin,
                safe_error_details=details,
                conflict=error,
            )
