#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical Task persistence repositories and durable event history."""

import asyncio
import heapq
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TypeVar

from linktools.core import environ

from ..core import (
    JsonValue,
    OperationKind,
    OperationLedgerInput,
    OperationLedgerRecord,
    OperationStatus,
    Principal,
    Page,
    ResourceKind,
    ResourceRef,
    TERMINAL_TASK_STATUSES,
    TaskStatus,
    canonical_sha256,
    validate_task_graph_id,
    principal_identity_payload,
    validate_lease_owner,
    validate_lease_seconds,
)
from ..errors import AIError, ErrorCode
from ..task import (
    TaskEvent,
    TaskGraph,
    TaskGraphAdmission,
    TaskGraphInspection,
    TaskGraphLimits,
    TaskGraphState,
    TaskGraphView,
    TaskLease,
    TaskNode,
    TaskNodeInspection,
    TaskNodeView,
    TaskResultRecord,
    TaskTerminalRecord,
)
from ._plan import PersistenceDomain
from .graph_turns import GraphCancelOwner as _TaskGraphCancelOwner
from .contracts import TaskPreparedInputRecord
from .repositories import (
    RepositoryBase,
    append_operation as _append_operation,
    projected_record,
    replace_checked,
    require_repository_tenant,
)
from .state import (
    RecordLeaseTransition,
    FactQuery,
    OperationQuery,
    RecordQuery,
    RecordReplacement,
    StateStore,
    StateTransaction,
    StoredFact,
    StoredRecord,
    active_state_scope,
    operation_key,
    stream_key,
)
from ._repository_common import decode_operation as _decode_operation

from ._task_events import (
    _TaskEventAppendConflict,
    _TaskEventDraft,
    _TaskEventState,
    _append_task_events,
    _decode_task_event,
    _task_event_head,
    _with_task_event_head,
    _task_completion_event_drafts,
    _task_event_stream,
    _task_graph_event_drafts,
    _task_node_event_drafts,
)
from ._task_summary import _TaskSummary
from ._task_state import (
    _aggregate_graph_status,
    _apply_graph_cancellation,
    _effective_graph_status,
    _is_sha256,
    _isolated_graph_status,
    _require_canonical_graph_status,
)

_logger = environ.get_logger("ai.runtime.state.task_repository")
_ValueT = TypeVar("_ValueT")
_TASK_EVENT_RETRY_LIMIT = 16
_TASK_NODE_READ_BATCH_SIZE = 256
_TASK_EVENT_RETRY_BASE_SECONDS = 0.001
_TASK_EVENT_RETRY_MAX_SECONDS = 0.05
_MAX_PENDING_TASK_OPERATIONS = 64
_COMMIT_READBACK_CODES = frozenset(
    {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}
)
_RECOVERY_REQUIRED_CODES = frozenset(
    {
        ErrorCode.TASK_INPUT_PROJECTION_FAILED.value,
        ErrorCode.TASK_EFFECT_UNKNOWN.value,
        ErrorCode.TOOL_EFFECT_UNKNOWN.value,
        ErrorCode.STORAGE_COMMIT_UNKNOWN.value,
        ErrorCode.STORAGE_RECOVERY_REQUIRED.value,
        ErrorCode.EXECUTION_START_UNKNOWN.value,
    }
)


def _validate_node_ids(node_ids: tuple[str, ...]) -> None:
    if not isinstance(node_ids, tuple):
        raise TypeError("node_ids must be a tuple")
    if any(not isinstance(node_id, str) or not node_id for node_id in node_ids):
        raise ValueError("node_ids must contain non-empty strings")
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("node_ids must not contain duplicates")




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


def _reuse_prepared_input(
    existing: TaskPreparedInputRecord,
    candidate: TaskPreparedInputRecord,
) -> TaskPreparedInputRecord:
    if (
        existing.graph_id != candidate.graph_id
        or existing.node_id != candidate.node_id
        or existing.tenant_id != candidate.tenant_id
        or existing.admission_digest != candidate.admission_digest
        or existing.task_ref != candidate.task_ref
        or existing.input_identity != candidate.input_identity
        or existing.source_refs != candidate.source_refs
        or existing.final_input_digest != candidate.final_input_digest
        or existing.request_identity != candidate.request_identity
        or existing.stored_user_input.digest != candidate.stored_user_input.digest
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"reason": "input_projection_nondeterministic"},
        )
    return existing


def _validate_task_lease_scope(lease: TaskLease, tenant_id: str) -> None:
    if lease.tenant_id != tenant_id:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
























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












class TaskRepositoryImpl(RepositoryBase):
    def __init__(self, store: StateStore, *, namespace: str, tenant_id: str) -> None:
        super().__init__(
            store, namespace=namespace, tenant_id=tenant_id, domain=PersistenceDomain.TASK
        )
        self._scheduler_definitions: tuple[str, tuple[TaskNode, ...]] | None = None

    def _graph_key(self, graph_id: str) -> bytes:
        return self._key("task_graph", (validate_task_graph_id(graph_id),))

    def _definition_key(self, graph_id: str, node_id: str) -> bytes:
        return self._key("task_node_definition", (graph_id, node_id))

    def _state_key(self, graph_id: str, node_id: str) -> bytes:
        return self._key("task_node_state", (graph_id, node_id))

    def _definition_parent(self, graph_id: str) -> bytes:
        return self._parent("task_node_definition", "graph", (graph_id,))

    def _state_parent(self, graph_id: str) -> bytes:
        return self._parent("task_node_state", "graph", (graph_id,))

    def _admission_key(self, graph_id: str) -> bytes:
        return self._key("task_admission", (graph_id,))

    def _recovery_scope(self) -> bytes:
        return self._scope("task_admission", "recoverable", ("graphs",))

    def _validate_admission_record(
        self,
        record: StoredRecord,
        graph_id: str,
    ) -> None:
        if (
            record.kind != "task_admission"
            or record.key != self._admission_key(graph_id)
            or record.scope_key != self._recovery_scope()
            or record.parent_key is not None
            or record.sort_key != record.key
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "admission_record_index_identity_mismatch"},
            )

    async def _graph_limits_in_transaction(
        self,
        transaction: StateTransaction,
        graph_id: str,
    ) -> TaskGraphLimits:
        record = await transaction.get_record(self._admission_key(graph_id))
        if record is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "graph_admission_record_missing"},
            )
        self._validate_admission_record(record, graph_id)
        admission = await self._decode(record, TaskGraphAdmission)
        if admission.graph_id != graph_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "graph_admission_identity_mismatch"},
            )
        return admission.limits

    def _result_key(self, graph_id: str, node_id: str) -> bytes:
        return self._key("task_result", (graph_id, node_id))

    def _prepared_input_key(self, graph_id: str, node_id: str) -> bytes:
        return self._key("task_prepared_input", (graph_id, node_id))

    def _prepared_input_parent(self, graph_id: str) -> bytes:
        return self._parent("task_prepared_input", "graph", (graph_id,))

    def _result_scope(self, graph_id: str) -> bytes:
        return self._scope("task_result", "graph", (graph_id,))

    def _result_parent(self, graph_id: str) -> bytes:
        return self._parent("task_result", "graph", (graph_id,))

    def _validate_graph_record(self, record: StoredRecord, graph_id: str) -> None:
        if (
            record.kind != "task_graph"
            or record.key != self._graph_key(graph_id)
            or record.scope_key is not None
            or record.parent_key is not None
            or record.sort_key != record.key
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "graph_record_index_identity_mismatch"},
            )

    def _validate_state_record(
        self,
        record: StoredRecord,
        graph_id: str,
        node_id: str,
    ) -> None:
        if (
            record.kind != "task_node_state"
            or record.key != self._state_key(graph_id, node_id)
            or record.scope_key is not None
            or record.parent_key != self._state_parent(graph_id)
            or record.sort_key != record.key
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "node_state_record_index_identity_mismatch"},
            )

    def _validate_definition_record(
        self,
        record: StoredRecord,
        graph_id: str,
        node_id: str,
    ) -> None:
        if (
            record.kind != "task_node_definition"
            or record.key != self._definition_key(graph_id, node_id)
            or record.scope_key is not None
            or record.parent_key != self._definition_parent(graph_id)
            or record.sort_key != record.key
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "node_definition_record_index_identity_mismatch"},
            )

    def _validate_result_record(
        self,
        record: StoredRecord,
        graph_id: str,
        node_id: str,
    ) -> None:
        if (
            record.kind != "task_result"
            or record.key != self._result_key(graph_id, node_id)
            or record.scope_key != self._result_scope(graph_id)
            or record.parent_key != self._result_parent(graph_id)
            or record.sort_key != record.key
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "task_result_record_index_identity_mismatch"},
            )

    async def get_results(
        self,
        graph_id: str,
        node_ids: tuple[str, ...],
        *,
        tenant_id: str,
    ) -> Mapping[str, TaskResultRecord]:
        if tenant_id != self._tenant_id:
            return {}
        _validate_node_ids(node_ids)
        if not node_ids:
            return {}

        async def read(transaction: StateTransaction) -> Mapping[str, TaskResultRecord]:
            return await self._results_in_transaction(transaction, graph_id, node_ids)

        return await self._store.read(read)

    async def _results_in_transaction(
        self, transaction: StateTransaction, graph_id: str, node_ids: tuple[str, ...],
    ) -> Mapping[str, TaskResultRecord]:
        keys = tuple(self._result_key(graph_id, node_id) for node_id in node_ids)
        records: dict[bytes, StoredRecord] = {}
        for offset in range(0, len(keys), _TASK_NODE_READ_BATCH_SIZE):
            records.update(await transaction.get_records(
                keys[offset:offset + _TASK_NODE_READ_BATCH_SIZE],
            ))
        result: dict[str, TaskResultRecord] = {}
        for node_id, key in zip(node_ids, keys, strict=True):
            record = records.get(key)
            if record is None:
                continue
            self._validate_result_record(record, graph_id, node_id)
            value = await self._decode(record, TaskResultRecord)
            if value.graph_id != graph_id or value.node_id != node_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "task_result_graph_or_node_mismatch"},
                )
            result[node_id] = value
        return result

    async def get_prepared_input(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
    ) -> TaskPreparedInputRecord | None:
        if tenant_id != self._tenant_id:
            return None
        record = await self._record(self._prepared_input_key(graph_id, node_id))
        if record is None:
            return None
        self._validate_prepared_input_record(record, graph_id, node_id)
        value = await self._decode(record, TaskPreparedInputRecord)
        if (
            value.graph_id != graph_id
            or value.node_id != node_id
            or value.tenant_id != tenant_id
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "prepared_input_graph_node_or_tenant_mismatch"},
            )
        return value

    async def publish_prepared_input(
        self,
        lease: TaskLease,
        record: TaskPreparedInputRecord,
        *,
        tenant_id: str,
    ) -> TaskPreparedInputRecord:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (
            record.graph_id != lease.graph_id
            or record.node_id != lease.node_id
            or record.tenant_id != tenant_id
            or record.published_fence != lease.fence
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskPreparedInputRecord:
            graph_key = self._graph_key(lease.graph_id)
            node_key = self._state_key(lease.graph_id, lease.node_id)
            definition_key = self._definition_key(lease.graph_id, lease.node_id)
            admission_key = self._admission_key(lease.graph_id)
            prepared_key = self._prepared_input_key(lease.graph_id, lease.node_id)
            records = await transaction.get_records(
                (graph_key, node_key, definition_key, admission_key, prepared_key)
            )
            graph_record = records.get(graph_key)
            state_record = records.get(node_key)
            definition_record = records.get(definition_key)
            admission_record = records.get(admission_key)
            if (
                graph_record is None
                or state_record is None
                or definition_record is None
                or admission_record is None
            ):
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_graph_record(graph_record, lease.graph_id)
            self._validate_state_record(state_record, lease.graph_id, lease.node_id)
            self._validate_definition_record(
                definition_record, lease.graph_id, lease.node_id
            )
            self._validate_admission_record(admission_record, lease.graph_id)
            admission = await self._decode(admission_record, TaskGraphAdmission)
            definition = await self._decode(definition_record, TaskNode)
            node = await self._decode(state_record, TaskNodeView)
            if (
                admission.graph_id != record.graph_id
                or admission.initial_request_digest != record.admission_digest
                or definition.task != record.task_ref
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "prepared_input_admission_or_task_binding_mismatch"},
                )
            now = await transaction.now()
            _require_live_task_lease(node, lease, now)

            existing_record = records.get(prepared_key)
            if existing_record is not None:
                self._validate_prepared_input_record(
                    existing_record, lease.graph_id, lease.node_id
                )
                existing = await self._decode(
                    existing_record, TaskPreparedInputRecord
                )
                return _reuse_prepared_input(existing, record)

            if (
                await transaction.guard_record(
                    graph_key,
                    expected_storage_revision=graph_record.storage_revision,
                )
                is None
                or await transaction.guard_record(
                    node_key,
                    expected_storage_revision=state_record.storage_revision,
                )
                is None
            ):
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            await transaction.insert_record(
                self._stored(
                    "task_prepared_input",
                    (lease.graph_id, lease.node_id),
                    record,
                    parent=self._prepared_input_parent(lease.graph_id),
                )
            )
            return record

        try:
            return await self._store.mutate(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            existing = await self.get_prepared_input(
                lease.graph_id,
                lease.node_id,
                tenant_id=tenant_id,
            )
            if existing is not None:
                return _reuse_prepared_input(existing, record)
            raise

    def _validate_prepared_input_record(
        self,
        record: StoredRecord,
        graph_id: str,
        node_id: str,
    ) -> None:
        if (
            record.kind != "task_prepared_input"
            or record.key != self._prepared_input_key(graph_id, node_id)
            or record.scope_key is not None
            or record.parent_key != self._prepared_input_parent(graph_id)
            or record.sort_key != record.key
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "prepared_input_record_index_identity_mismatch"},
            )

    async def renew(
        self, lease: TaskLease, *, tenant_id: str, lease_seconds: int
    ) -> TaskLease:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        validate_lease_seconds(lease_seconds)

        async def mutate(transaction: StateTransaction) -> TaskLease:
            records = await transaction.get_records(
                (
                    self._graph_key(lease.graph_id),
                    self._state_key(lease.graph_id, lease.node_id),
                    self._definition_key(lease.graph_id, lease.node_id),
                )
            )
            graph_record = records.get(self._graph_key(lease.graph_id))
            node_record = records.get(self._state_key(lease.graph_id, lease.node_id))
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_graph_record(graph_record, lease.graph_id)
            self._validate_state_record(node_record, lease.graph_id, lease.node_id)
            node = await self._node_in_transaction(
                transaction,
                lease.graph_id,
                lease.node_id,
                missing_code=ErrorCode.TASK_FENCE_STALE,
            )
            now = await transaction.now()
            _require_live_task_lease(node, lease, now)
            renewed = await transaction.transition_record_lease(
                node_record.key,
                expected_storage_revision=node_record.storage_revision,
                transition=RecordLeaseTransition("renew", lease.owner, lease.fence, lease_seconds),
            )
            if renewed is None or renewed.lease_expires_at is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            return replace(lease, lease_expires_at=renewed.lease_expires_at)

        try:
            return await self._store.mutate(mutate)
        except AIError as error:
            if error.code is ErrorCode.STORAGE_CONFLICT:
                raise AIError(ErrorCode.TASK_FENCE_STALE) from error
            raise

    async def list_nodes(
        self, graph_id: str, *, tenant_id: str
    ) -> tuple[TaskNodeView, ...]:
        if tenant_id != self._tenant_id:
            return ()
        return await self.state_store.read(
            lambda transaction: self._nodes_in_transaction(transaction, graph_id)
        )

    async def _nodes_in_transaction(
        self,
        transaction: StateTransaction,
        graph_id: str,
    ) -> tuple[TaskNodeView, ...]:
        _, states = await self._nodes_with_definitions_in_transaction(
            transaction, graph_id
        )
        return states

    async def _nodes_with_definitions_in_transaction(
        self,
        transaction: StateTransaction,
        graph_id: str,
        cached_definitions: tuple[TaskNode, ...] | None = None,
    ) -> tuple[tuple[TaskNode, ...], tuple[TaskNodeView, ...]]:
        state_records = await transaction.list_records(
            RecordQuery(
                parent_key=self._state_parent(graph_id),
                kind="task_node_state",
            )
        )
        states: dict[str, TaskNodeView] = {}
        for record in state_records:
            value = await self._decode(record, TaskNodeView)
            self._validate_state_record(record, graph_id, value.node_id)
            if value.node_id in states:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "duplicate_task_node_state"},
                )
            states[value.node_id] = value
        definitions = {
            node.node_id: node for node in cached_definitions or ()
        }
        if cached_definitions is None or set(definitions) != set(states):
            definition_records = await transaction.list_records(
                RecordQuery(
                    parent_key=self._definition_parent(graph_id),
                    kind="task_node_definition",
                )
            )
            definitions = {}
            for record in definition_records:
                value = await self._decode(record, TaskNode)
                self._validate_definition_record(record, graph_id, value.node_id)
                if value.node_id in definitions:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "duplicate_task_node_definition"},
                    )
                definitions[value.node_id] = value
        if set(definitions) != set(states):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "task_node_definitions_and_states_differ"},
            )
        ordered = tuple(sorted(definitions))
        return (
            tuple(definitions[node_id] for node_id in ordered),
            tuple(
                replace(states[node_id], dependencies=definitions[node_id].dependencies)
                for node_id in ordered
            ),
        )

    async def _node(self, graph_id: str, node_id: str, tenant_id: str) -> TaskNodeView:
        require_repository_tenant(tenant_id, self._tenant_id)
        return await self.state_store.read(
            lambda transaction: self._node_in_transaction(
                transaction,
                graph_id,
                node_id,
                missing_code=ErrorCode.STORAGE_NOT_FOUND,
            )
        )

    async def _update_node_in_transaction(
        self,
        transaction: StateTransaction,
        current: TaskNodeView,
        value: TaskNodeView,
        node_record: StoredRecord,
        graph_record: StoredRecord,
    ) -> None:
        drafts = _task_node_event_drafts(current, value)
        previous_sequence = _task_event_head(graph_record)
        next_graph = replace(graph_record, storage_revision=graph_record.storage_revision + 1)
        if current.status is not value.status:
            summary = _TaskSummary.read(graph_record)
            if summary is None:
                before = await self._event_state_in_transaction(transaction, current.graph_id)
                if before is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "node_state_missing_before_update"},
                    )
                summary = _TaskSummary.build(before.node_states, before.graph.nodes)
            definition_record = await transaction.get_record(self._definition_key(current.graph_id, current.node_id))
            if definition_record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "node_definition_missing_before_update"},
                )
            self._validate_definition_record(definition_record, current.graph_id, current.node_id)
            definition = await self._decode(definition_record, TaskNode)
            summary = await self._transition_summary_in_transaction(
                transaction, graph_record, summary, current, value, definition,
            )
            next_graph = summary.attach(next_graph)
        if drafts:
            if not await transaction.replace_record(
                _with_task_event_head(next_graph, previous_sequence + len(drafts)),
                expected_storage_revision=graph_record.storage_revision,
            ):
                raise _TaskEventAppendConflict()
        elif await transaction.guard_record(
            graph_record.key, expected_storage_revision=graph_record.storage_revision,
        ) is None:
            raise _TaskEventAppendConflict()
        replacement = await self._node_replacement(current, value, node_record)
        await replace_checked(transaction, replacement.record, replacement.expected_storage_revision)
        await _append_task_events(
            transaction, namespace=self._namespace, tenant_id=self._tenant_id, domain=self._domain.value,
            graph_id=current.graph_id, graph_key=graph_record.key, drafts=drafts, previous_sequence=previous_sequence,
        )

    async def _transition_summary_in_transaction(
        self,
        transaction: StateTransaction,
        graph_record: StoredRecord,
        summary: _TaskSummary,
        current: TaskNodeView,
        value: TaskNodeView,
        definition: TaskNode,
    ) -> _TaskSummary:
        try:
            return summary.transition(current, value, definition)
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_INTEGRITY_ERROR:
                raise
            # A cached header and a later target read can straddle another
            # writer in READ COMMITTED. Prove the generation before reporting
            # a derived-count inconsistency; a successful guard is rolled back.
            guarded = await transaction.guard_record(
                graph_record.key,
                expected_storage_revision=graph_record.storage_revision,
            )
            if guarded is None:
                raise _TaskEventAppendConflict() from error
            raise

    async def _node_replacement(
        self, current: TaskNodeView, value: TaskNodeView, node_record: StoredRecord,
    ) -> RecordReplacement:
        self._validate_state_record(node_record, current.graph_id, current.node_id)
        stored_node = await self._decode(node_record, TaskNodeView)
        stored_node = replace(stored_node, dependencies=current.dependencies)
        if stored_node != current:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        return RecordReplacement(projected_record(self, node_record, value), node_record.storage_revision)

    async def _mutate_with_event_retry(
        self,
        operation: Callable[[StateTransaction], Awaitable[_ValueT]],
    ) -> _ValueT:
        for attempt in range(_TASK_EVENT_RETRY_LIMIT):
            try:
                return await self.state_store.mutate(operation)
            except _TaskEventAppendConflict as error:
                if attempt + 1 == _TASK_EVENT_RETRY_LIMIT:
                    raise AIError(ErrorCode.STORAGE_CONFLICT) from error
                delay = min(
                    _TASK_EVENT_RETRY_BASE_SECONDS * (2**attempt),
                    _TASK_EVENT_RETRY_MAX_SECONDS,
                )
                await asyncio.sleep(delay)
        raise AIError(ErrorCode.STORAGE_CONFLICT)

    async def _event_state_in_transaction(
        self,
        transaction: StateTransaction,
        graph_id: str,
        cached_definitions: tuple[TaskNode, ...] | None = None,
    ) -> _TaskEventState | None:
        graph_record = await transaction.get_record(self._graph_key(graph_id))
        if graph_record is None:
            return None
        self._validate_graph_record(graph_record, graph_id)
        header = await self._decode(graph_record, TaskGraphView)
        _require_canonical_graph_status(header.status)
        definitions, states = await self._nodes_with_definitions_in_transaction(
            transaction, graph_id, cached_definitions
        )
        graph = TaskGraph(graph_id, definitions)
        if tuple(state.node_id for state in states) != tuple(
            node.node_id for node in graph.nodes
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "event_projection_node_order_differs_from_graph"},
            )
        summary = _TaskSummary.read(graph_record)
        scope = active_state_scope()
        if summary is not None and (scope is None or not scope.writable):
            summary.validate(states, definitions)
        return _TaskEventState(
            TaskGraphView(graph.graph_id, header.status, graph.nodes),
            states,
            graph_record.storage_revision,
            _task_event_head(graph_record),
        )

    async def _graph_state_in_transaction(
        self,
        transaction: StateTransaction,
        graph_id: str,
    ) -> TaskGraphState | None:
        state = await self._event_state_in_transaction(transaction, graph_id)
        if state is None:
            return None
        return self._graph_state_from_projection(state)

    @staticmethod
    def _graph_state_from_projection(state: _TaskEventState) -> TaskGraphState:
        return TaskGraphState(
            state.graph.graph_id,
            _effective_graph_status(state.graph, state.node_states),
            state.graph.nodes,
            state.node_states,
            state.event_head,
        )

    async def _node_in_transaction(
        self,
        transaction: StateTransaction,
        graph_id: str,
        node_id: str,
        *,
        missing_code: ErrorCode,
    ) -> TaskNodeView:
        record = await transaction.get_record(self._state_key(graph_id, node_id))
        if record is None:
            raise AIError(missing_code)
        self._validate_state_record(record, graph_id, node_id)
        value = await self._decode(record, TaskNodeView)
        if value.graph_id != graph_id or value.node_id != node_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "node_state_graph_or_node_mismatch"},
            )
        definition_record = await transaction.get_record(
            self._definition_key(graph_id, node_id)
        )
        if definition_record is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "node_definition_missing_for_state"},
            )
        self._validate_definition_record(definition_record, graph_id, node_id)
        definition = await self._decode(definition_record, TaskNode)
        return replace(value, dependencies=definition.dependencies)

    def _task_node_record(
        self,
        current: StoredRecord,
        value: TaskNodeView,
    ) -> StoredRecord:
        self._validate_state_record(current, value.graph_id, value.node_id)
        candidate = self._stored(
            "task_node_state",
            (value.graph_id, value.node_id),
            value,
            parent=self._state_parent(value.graph_id),
            state=value.status.value,
        )
        return replace(candidate, storage_revision=current.storage_revision + 1)

    async def _apply_graph_transition(
        self,
        transaction: StateTransaction,
        before: _TaskEventState,
        graph_record: StoredRecord,
        next_nodes: tuple[TaskNodeView, ...],
        next_status: TaskStatus,
    ) -> _TaskEventState:
        if len(next_nodes) != len(before.node_states):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "transition_node_count_differs_from_predecessor"},
            )
        changes = tuple(
            (current, value)
            for current, value in zip(before.node_states, next_nodes, strict=True)
            if current != value
        )
        view = TaskGraphView(before.graph.graph_id, next_status, before.graph.nodes)
        graph_changed = (
            before.graph.status is not next_status
            or graph_record.state != next_status.value
        )
        drafts: list[_TaskEventDraft] = []
        for current, value in changes:
            drafts.extend(_task_node_event_drafts(current, value))
        drafts.extend(_task_graph_event_drafts(before.graph, view))
        event_drafts = tuple(drafts)
        summary = _TaskSummary.build(next_nodes, before.graph.nodes)
        previous_summary = _TaskSummary.read(graph_record)
        previous_sequence = _task_event_head(graph_record)
        if changes or graph_changed:
            expected_revision = before.graph_storage_revision
            if expected_revision is None or graph_record.storage_revision != expected_revision:
                raise _TaskEventAppendConflict()
            if graph_changed or summary != previous_summary or event_drafts:
                next_graph = summary.attach(projected_record(
                    self, graph_record, replace(before.graph, status=next_status),
                ))
                if not await transaction.replace_record(
                    _with_task_event_head(next_graph, previous_sequence + len(event_drafts)),
                    expected_storage_revision=expected_revision,
                ):
                    raise _TaskEventAppendConflict()
            else:
                guarded = await transaction.guard_record(
                    self._graph_key(before.graph.graph_id),
                    expected_storage_revision=expected_revision,
                )
                if guarded is None:
                    raise _TaskEventAppendConflict()
            if previous_summary is not None:
                previous_summary.validate(before.node_states, before.graph.nodes)

        replacements: list[RecordReplacement] = []
        if changes:
            node_keys = tuple(
                self._state_key(before.graph.graph_id, current.node_id)
                for current, _ in changes
            )
            node_records = await transaction.get_records(node_keys)
            if len(node_records) != len(node_keys):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "transition_node_state_set_incomplete"},
                )
            for current, value in changes:
                node_record = node_records.get(
                    self._state_key(before.graph.graph_id, current.node_id)
                )
                if node_record is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "transition_target_node_record_missing"},
                    )
                self._validate_state_record(
                    node_record,
                    before.graph.graph_id,
                    current.node_id,
                )
                stored_node = await self._decode(node_record, TaskNodeView)
                stored_node = replace(
                    stored_node,
                    dependencies=current.dependencies,
                )
                if stored_node != current:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                replacements.append(
                    RecordReplacement(
                        self._task_node_record(node_record, value),
                        node_record.storage_revision,
                    )
                )
        if replacements:
            await transaction.replace_records(tuple(replacements))
        await _append_task_events(
            transaction,
            namespace=self._namespace,
            tenant_id=self._tenant_id,
            domain=self._domain.value,
            graph_id=before.graph.graph_id,
            graph_key=self._graph_key(before.graph.graph_id),
            drafts=event_drafts,
            previous_sequence=previous_sequence,
        )
        return _TaskEventState(view, next_nodes, event_head=previous_sequence + len(event_drafts))

    async def get_header(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> ResourceRef | None:
        if tenant_id != self._tenant_id:
            return None
        record = await self._record(self._graph_key(graph_id))
        if record is None:
            return None
        self._validate_graph_record(record, graph_id)
        graph = await self._decode(record, TaskGraphView)
        if graph.graph_id != graph_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "graph_header_identity_mismatch"},
            )
        return ResourceRef(ResourceKind.TASK_GRAPH, graph_id, tenant_id)

    async def get_graph(self, graph_id: str, *, tenant_id: str) -> TaskGraphView | None:
        if tenant_id != self._tenant_id:
            return None
        state = await self.graph_state(graph_id, tenant_id=tenant_id)
        if state is None:
            return None
        return TaskGraphView(state.graph_id, state.status, state.nodes)

    async def inspect_graph_state(
        self, graph_id: str, *, tenant_id: str,
    ) -> TaskGraphInspection | None:
        if tenant_id != self._tenant_id:
            return None

        async def read(transaction: StateTransaction) -> TaskGraphInspection | None:
            record = await transaction.get_record(self._graph_key(graph_id))
            if record is None:
                return None
            self._validate_graph_record(record, graph_id)
            header = await self._decode(record, TaskGraphView)
            _require_canonical_graph_status(header.status)
            if header.graph_id != graph_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_header_identity_mismatch"},
                )
            summary = _TaskSummary.read(record)
            if summary is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_summary_missing"},
                )
            nodes: dict[str, TaskNodeInspection] = {}
            for row in await transaction.list_records(
                RecordQuery(parent_key=self._state_parent(graph_id), kind="task_node_state")
            ):
                node = await self._decode(row, TaskNodeView)
                self._validate_state_record(row, graph_id, node.node_id)
                if node.graph_id != graph_id or node.node_id in nodes:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "graph_inspection_node_identity_mismatch"},
                    )
                nodes[node.node_id] = TaskNodeInspection(
                    node.node_id, node.status, node.error_code, node.safe_error_details, node.execution_id,
                )
            counts = Counter(node.status for node in nodes.values())
            if counts != Counter(summary.counts):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_summary_counts_differ"},
                )
            return TaskGraphInspection(
                graph_id, _apply_graph_cancellation(header.status, summary.status(), counts),
                tuple(nodes[key] for key in sorted(nodes)), _task_event_head(record),
            )

        return await self.state_store.read(read)

    async def graph_state(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskGraphState | None:
        if tenant_id != self._tenant_id:
            return None
        return await self.state_store.read(
            lambda transaction: self._graph_state_in_transaction(
                transaction,
                graph_id,
            )
        )

    async def result_header(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> tuple[TaskGraph, int] | None:
        if tenant_id != self._tenant_id:
            return None

        async def read(
            transaction: StateTransaction,
        ) -> tuple[TaskGraph, int] | None:
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                return None
            await self._validate_result_graph_header(graph_record, graph_id)
            definition_records = await transaction.list_records(
                RecordQuery(
                    parent_key=self._definition_parent(graph_id),
                    kind="task_node_definition",
                )
            )
            definitions: list[TaskNode] = []
            for record in definition_records:
                definition = await self._decode(record, TaskNode)
                self._validate_definition_record(
                    record,
                    graph_id,
                    definition.node_id,
                )
                definitions.append(definition)
            definitions.sort(key=lambda value: value.node_id)
            graph = TaskGraph(graph_id, tuple(definitions))
            return graph, _task_event_head(graph_record)

        return await self.state_store.read(read)

    async def result_event_sequence(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> int | None:
        if tenant_id != self._tenant_id:
            return None
        graph_record = await self._record(self._graph_key(graph_id))
        if graph_record is None:
            return None
        await self._validate_result_graph_header(graph_record, graph_id)
        return _task_event_head(graph_record)

    async def _validate_result_graph_header(self, record: StoredRecord, graph_id: str) -> None:
        self._validate_graph_record(record, graph_id)
        header = await self._decode(record, TaskGraphView)
        if header.graph_id != graph_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "graph_readback_header_identity_mismatch"},
            )
        _require_canonical_graph_status(header.status)

    async def get_node_states(
        self,
        graph_id: str,
        node_ids: tuple[str, ...],
        *,
        tenant_id: str,
    ) -> tuple[TaskNodeView, ...]:
        if tenant_id != self._tenant_id:
            return ()
        _validate_node_ids(node_ids)
        if not node_ids:
            return ()

        async def read(transaction: StateTransaction) -> tuple[TaskNodeView, ...]:
            return await self._node_states_in_transaction(transaction, graph_id, node_ids)

        return await self.state_store.read(read)

    async def get_dependency_records(
        self, graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str,
    ) -> tuple[tuple[TaskNodeView, ...], Mapping[str, TaskResultRecord]]:
        """Read requested states and successful result metadata in one transaction.

        States retain request order; results include only present SUCCEEDED
        records. Missing states/definitions and malformed records are errors.
        No result bodies are loaded; backend read isolation remains unchanged.
        """
        if tenant_id != self._tenant_id:
            return (), {}
        _validate_node_ids(node_ids)
        if not node_ids:
            return (), {}

        async def read(transaction: StateTransaction) -> tuple[tuple[TaskNodeView, ...], Mapping[str, TaskResultRecord]]:
            states = await self._node_states_in_transaction(transaction, graph_id, node_ids)
            successful = tuple(state.node_id for state in states if state.status is TaskStatus.SUCCEEDED)
            results = await self._results_in_transaction(transaction, graph_id, successful)
            return states, results

        return await self.state_store.read(read)

    async def _node_states_in_transaction(
        self, transaction: StateTransaction, graph_id: str, node_ids: tuple[str, ...],
    ) -> tuple[TaskNodeView, ...]:
        state_keys = tuple(self._state_key(graph_id, node_id) for node_id in node_ids)
        definition_keys = tuple(
            self._definition_key(graph_id, node_id) for node_id in node_ids
        )
        records: dict[bytes, StoredRecord] = {}
        for offset in range(0, len(node_ids), _TASK_NODE_READ_BATCH_SIZE):
            end = offset + _TASK_NODE_READ_BATCH_SIZE
            records.update(await transaction.get_records(
                state_keys[offset:end] + definition_keys[offset:end],
            ))
        states: list[TaskNodeView] = []
        for node_id, state_key, definition_key in zip(
            node_ids,
            state_keys,
            definition_keys,
            strict=True,
        ):
            state_record = records.get(state_key)
            definition_record = records.get(definition_key)
            if state_record is None or definition_record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_node_state_or_definition_missing"},
                )
            self._validate_state_record(state_record, graph_id, node_id)
            self._validate_definition_record(
                definition_record,
                graph_id,
                node_id,
            )
            state = await self._decode(state_record, TaskNodeView)
            definition = await self._decode(definition_record, TaskNode)
            if (
                state.graph_id != graph_id
                or state.node_id != node_id
                or definition.node_id != node_id
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_node_state_or_definition_identity_mismatch"},
                )
            states.append(replace(state, dependencies=definition.dependencies))
        return tuple(states)

    async def list_events(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        limit: int,
    ) -> Page[TaskEvent]:
        if tenant_id != self._tenant_id:
            return Page(())
        if (
            isinstance(after_event_seq, bool)
            or not isinstance(after_event_seq, int)
            or after_event_seq < 0
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
        ):
            raise AIError(ErrorCode.PAGE_LIMIT_INVALID)
        stream = _task_event_stream(
            self._namespace,
            self._tenant_id,
            self._domain.value,
            graph_id,
        )
        owner = self._graph_key(graph_id)

        async def read(
            transaction: StateTransaction,
        ) -> tuple[tuple[StoredFact, ...], bool]:
            query_limit = min(limit + 1, 1000)
            values = await transaction.list_facts(
                FactQuery(
                    stream,
                    after_sequence=after_event_seq,
                    limit=query_limit,
                )
            )
            has_more = len(values) > limit
            if not has_more and limit == 1000 and len(values) == limit:
                probe = await transaction.list_facts(
                    FactQuery(
                        stream,
                        after_sequence=values[-1].sequence,
                        limit=1,
                    )
                )
                has_more = bool(probe)
            return values, has_more

        values, has_more = await self.state_store.read(read)
        items: list[TaskEvent] = []
        expected_event_seq = after_event_seq
        for value in values[:limit]:
            expected_event_seq += 1
            if (
                value.stream_key != stream
                or value.owner_key != owner
                or value.subject_id is not None
                or value.sequence != expected_event_seq
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_event_stream_owner_subject_or_sequence_mismatch"},
                )
            event = _decode_task_event(graph_id, value)
            if value.state is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_event_unexpected_state"},
                )
            items.append(event)
        page_items = tuple(items)
        return Page(
            page_items,
            str(page_items[-1].event_seq) if has_more and page_items else None,
        )

    async def latest_event(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskEvent | None:
        if tenant_id != self._tenant_id:
            return None
        stream = _task_event_stream(
            self._namespace,
            self._tenant_id,
            self._domain.value,
            graph_id,
        )
        owner = self._graph_key(graph_id)

        async def read(transaction: StateTransaction) -> TaskEvent | None:
            values = await transaction.list_facts(
                FactQuery(stream, latest=True, limit=1)
            )
            if not values:
                return None
            fact = values[0]
            if (
                fact.stream_key != stream
                or fact.owner_key != owner
                or fact.subject_id is not None
                or fact.state is not None
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_event_stream_owner_subject_or_state_mismatch"},
                )
            return _decode_task_event(graph_id, fact)

        return await self.state_store.read(read)

    async def _guard_graph_recovery_operation_in_transaction(
        self, transaction: StateTransaction, graph_id: str, operation: OperationLedgerRecord,
    ) -> None:
        if (operation.tenant_id != self._tenant_id or operation.resource_id != graph_id
                or operation.execution_id is not None or operation.resource_kind is not ResourceKind.TASK_GRAPH
                or operation.operation_kind is not OperationKind.TASK_RECOVER
                or operation.status not in {OperationStatus.RUNNING, OperationStatus.SUCCEEDED}):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        op_key = operation_key(self._namespace, self._tenant_id, self._domain.value, operation.operation_id)
        stored = await transaction.get_operation(op_key)
        if stored is None or _decode_operation(
            stored, namespace=self._namespace, tenant_id=self._tenant_id, domain=self._domain,
        ) != operation:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        if not await transaction.replace_operation(stored, expected_state=operation.status.value):
            raise AIError(ErrorCode.TASK_FENCE_STALE)

    async def _guard_recovering_bound_execution_in_transaction(
        self, transaction: StateTransaction, lease: TaskLease, operation: OperationLedgerRecord,
        *, execution_id: str,
    ) -> None:
        if (lease.fence < 2 or lease.recovery_operation_id != operation.operation_id or lease.recovery_actor is None
                or operation.request_digest != canonical_sha256({
                    "action": "task.recover", "principal": principal_identity_payload(lease.recovery_actor),
                    "graph_id": lease.graph_id,
                })):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        await self._guard_graph_recovery_operation_in_transaction(transaction, lease.graph_id, operation)
        await self._guard_bound_execution_in_transaction(transaction, lease, execution_id=execution_id)

    async def _guard_cancelled_execution_in_transaction(
        self, transaction: StateTransaction, owner: _TaskGraphCancelOwner, *, execution_id: str,
    ) -> None:
        operation = owner.operation
        if (operation.tenant_id != self._tenant_id
                or operation.operation_kind is not OperationKind.TASK_CANCEL
                or operation.resource_kind is not ResourceKind.TASK_GRAPH
                or operation.execution_id not in {None, execution_id}
                or operation.status not in {OperationStatus.RUNNING, OperationStatus.EFFECT_UNKNOWN}):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        graph_id = operation.resource_id
        op_key = operation_key(self._namespace, self._tenant_id, self._domain.value, operation.operation_id)
        stored = await transaction.get_operation(op_key)
        if stored is None or _decode_operation(
            stored, namespace=self._namespace, tenant_id=self._tenant_id, domain=self._domain,
        ) != operation:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        node_key = self._state_key(graph_id, owner.node_id)
        node_record = await transaction.get_record(node_key)
        if node_record is None:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        self._validate_state_record(node_record, graph_id, owner.node_id)
        node = await self._decode(node_record, TaskNodeView)
        if (node.graph_id != graph_id or node.node_id != owner.node_id or node.execution_id != execution_id
                or node.status not in {TaskStatus.RUNNING, TaskStatus.RECOVERY_REQUIRED}):
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        if node.status is TaskStatus.RUNNING and (
                node.lease_expires_at is None or node.lease_expires_at > await transaction.now()):
            raise AIError(ErrorCode.TASK_OWNER_CONFLICT)
        if not await transaction.replace_operation(stored, expected_state=operation.status.value):
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        if await transaction.guard_record_revision(node_key, expected_storage_revision=node_record.storage_revision) is None:
            raise AIError(ErrorCode.TASK_FENCE_STALE)

    async def _guard_bound_execution_in_transaction(
        self, transaction: StateTransaction, lease: TaskLease, *, execution_id: str,
    ) -> None:
        """Fence dispatch against the current, already-bound task producer."""
        _validate_task_lease_scope(lease, self._tenant_id)
        if lease.execution_id not in {None, execution_id}:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        key = self._state_key(lease.graph_id, lease.node_id)
        record = await transaction.get_record(key)
        if record is None:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        self._validate_state_record(record, lease.graph_id, lease.node_id)
        node = await self._decode(record, TaskNodeView)
        _require_live_task_lease(node, lease, await transaction.now())
        if (node.execution_id != execution_id or node.recovery_operation_id != lease.recovery_operation_id
                or node.recovery_actor != lease.recovery_actor):
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        if await transaction.guard_record_revision(key, expected_storage_revision=record.storage_revision) is None:
            raise AIError(ErrorCode.TASK_FENCE_STALE)

    async def _require_unbound_task_lease(self, lease: TaskLease) -> None:
        _validate_task_lease_scope(lease, self._tenant_id)

        async def read(transaction: StateTransaction) -> None:
            record = await transaction.get_record(self._state_key(lease.graph_id, lease.node_id))
            if record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_state_record(record, lease.graph_id, lease.node_id)
            node = await self._decode(record, TaskNodeView)
            _require_live_task_lease(node, lease, await transaction.now())
            if node.execution_id is not None:
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT)

        await self.state_store.read(read)

    async def bind_execution(
        self,
        lease: TaskLease,
        *,
        tenant_id: str,
        execution_id: str,
    ) -> TaskNodeView:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            graph_key = self._graph_key(lease.graph_id)
            node_key = self._state_key(lease.graph_id, lease.node_id)
            records = await transaction.get_records(
                (graph_key, node_key, self._definition_key(lease.graph_id, lease.node_id)),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_graph_record(graph_record, lease.graph_id)
            self._validate_state_record(node_record, lease.graph_id, lease.node_id)
            node = await self._node_in_transaction(
                transaction,
                lease.graph_id,
                lease.node_id,
                missing_code=ErrorCode.TASK_FENCE_STALE,
            )
            now = await transaction.now()
            _require_live_task_lease(node, lease, now)
            if node.execution_id is not None:
                if node.execution_id == execution_id:
                    return node
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
            value = replace(node, execution_id=execution_id)
            await self._update_node_in_transaction(transaction, node, value, node_record, graph_record)
            return value

        return await self._mutate_with_event_retry(mutate)


    async def handoff_execution(
        self,
        lease: TaskLease,
        *,
        tenant_id: str,
        execution_id: str,
        occupies_concurrency: bool = True,
    ) -> TaskNodeView:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")
        if not isinstance(occupies_concurrency, bool):
            raise TypeError("occupies_concurrency must be bool")

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            graph_key = self._graph_key(lease.graph_id)
            node_key = self._state_key(lease.graph_id, lease.node_id)
            records = await transaction.get_records(
                (graph_key, node_key, self._definition_key(lease.graph_id, lease.node_id)),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_graph_record(graph_record, lease.graph_id)
            self._validate_state_record(node_record, lease.graph_id, lease.node_id)
            node = await self._node_in_transaction(
                transaction,
                lease.graph_id,
                lease.node_id,
                missing_code=ErrorCode.TASK_FENCE_STALE,
            )
            if node.status is TaskStatus.WAITING and node.execution_id == execution_id:
                if node.fence != lease.fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                if node.owner is not None or node.lease_expires_at is not None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "unclaimed_node_retains_owner_or_lease"},
                    )
                if node.occupies_concurrency != occupies_concurrency:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                return node
            now = await transaction.now()
            _require_live_task_lease(node, lease, now)
            if (
                node.execution_id is not None
                and node.execution_id != execution_id
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "node_handoff_execution_mismatch"},
                )
            value = replace(
                node,
                status=TaskStatus.WAITING,
                owner=None,
                lease_expires_at=None,
                execution_id=execution_id,
                result_digest=None,
                error_code=None,
                error_digest=None,
                next_attempt_at=None,
                occupies_concurrency=occupies_concurrency,
            )
            await self._update_node_in_transaction(transaction, node, value, node_record, graph_record)
            return value

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._node(lease.graph_id, lease.node_id, tenant_id)
            if current.fence != lease.fence:
                raise AIError(ErrorCode.TASK_FENCE_STALE) from error
            if current.status is TaskStatus.WAITING and current.execution_id == execution_id:
                if (
                    current.owner is None
                    and current.lease_expires_at is None
                    and current.occupies_concurrency == occupies_concurrency
                ):
                    return current
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error
            if current.execution_id == execution_id and current.status in TERMINAL_TASK_STATUSES | {TaskStatus.RECOVERY_REQUIRED}:
                raise AIError(ErrorCode.TASK_NOT_READY) from error
            if current.status is TaskStatus.RUNNING and current.execution_id == execution_id:
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={
                            "phase": "task_execution_handoff",
                            "graph_id": lease.graph_id,
                            "node_id": lease.node_id,
                        },
                    ) from error
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error
            if current.execution_id is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "node_handoff_already_has_execution"},
                ) from error
            if current.owner != lease.owner:
                raise AIError(ErrorCode.TASK_OWNER_CONFLICT) from error
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_execution_handoff",
                        "graph_id": lease.graph_id,
                        "node_id": lease.node_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def requeue_retry(
        self,
        lease: TaskLease,
        *,
        tenant_id: str,
        execution_id: str,
        next_attempt_at: datetime,
    ) -> TaskNodeView:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (
            not isinstance(execution_id, str)
            or not execution_id.strip()
            or not isinstance(next_attempt_at, datetime)
            or next_attempt_at.tzinfo is None
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            before = await self._event_state_in_transaction(transaction, lease.graph_id)
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            graph_record = await transaction.get_record(self._graph_key(lease.graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            current = next(
                (node for node in before.node_states if node.node_id == lease.node_id),
                None,
            )
            if current is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            now = await transaction.now()
            _require_live_task_lease(current, lease, now)
            if current.execution_id != execution_id:
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
            value = replace(
                current,
                status=TaskStatus.READY,
                owner=None,
                lease_expires_at=None,
                next_attempt_at=next_attempt_at,
                occupies_concurrency=False,
                result_digest=None,
                error_code=None,
                error_digest=None,
            )
            next_nodes = tuple(
                value if node.node_id == lease.node_id else node
                for node in before.node_states
            )
            await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )
            return value

        return await self._mutate_with_event_retry(mutate)


    async def _mark_bound_graph_deferred_ready_in_transaction(
        self, transaction: StateTransaction, *, graph_id: str, node_id: str, expected_fence: int, execution_id: str,
    ) -> None:
        """Queue the exact passive node only after the paired deferred receipts were proved."""
        if type(expected_fence) is not int or expected_fence < 1:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        graph_key = self._graph_key(graph_id)
        node_key = self._state_key(graph_id, node_id)
        records = await transaction.get_records((graph_key, node_key))
        graph_record, node_record = records.get(graph_key), records.get(node_key)
        if graph_record is None or node_record is None:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        self._validate_graph_record(graph_record, graph_id)
        self._validate_state_record(node_record, graph_id, node_id)
        node = await self._decode(node_record, TaskNodeView)
        if (node.graph_id != graph_id or node.node_id != node_id or node.execution_id != execution_id
                or node.status is not TaskStatus.WAITING or node.fence != expected_fence
                or node.owner is not None or node.lease_expires_at is not None):
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        value = replace(node, status=TaskStatus.READY, occupies_concurrency=False, next_attempt_at=None)
        await self._update_node_in_transaction(transaction, node, value, node_record, graph_record)

    async def requeue_waiting_retry(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        expected_fence: int,
        execution_id: str,
        next_attempt_at: datetime,
    ) -> TaskNodeView:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (
            not isinstance(graph_id, str)
            or not graph_id.strip()
            or not isinstance(node_id, str)
            or not node_id.strip()
            or isinstance(expected_fence, bool)
            or not isinstance(expected_fence, int)
            or expected_fence < 1
            or not isinstance(execution_id, str)
            or not execution_id.strip()
            or not isinstance(next_attempt_at, datetime)
            or next_attempt_at.tzinfo is None
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            before = await self._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            current = next(
                (node for node in before.node_states if node.node_id == node_id),
                None,
            )
            if (
                current is None
                or current.status is not TaskStatus.WAITING
                or current.fence != expected_fence
                or current.execution_id != execution_id
                or current.owner is not None
                or current.lease_expires_at is not None
            ):
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            value = replace(
                current,
                status=TaskStatus.READY,
                owner=None,
                lease_expires_at=None,
                next_attempt_at=next_attempt_at,
                occupies_concurrency=False,
                result_digest=None,
                error_code=None,
                error_digest=None,
                error_origin=None,
                safe_error_details={},
            )
            next_nodes = tuple(
                value if node.node_id == node_id else node
                for node in before.node_states
            )
            await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )
            return value

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._node(graph_id, node_id, tenant_id)
            if (
                current.status is TaskStatus.READY
                and current.fence == expected_fence
                and current.execution_id == execution_id
                and current.next_attempt_at == next_attempt_at
            ):
                return current
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_waiting_retry",
                        "graph_id": graph_id,
                        "node_id": node_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error


    async def mark_recovery_required(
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
    ) -> TaskNodeView:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if error_code not in _RECOVERY_REQUIRED_CODES or not _is_sha256(error_digest):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if error_origin not in {"node", "execution"}:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if lease is None:
            if (
                not isinstance(graph_id, str)
                or not graph_id.strip()
                or not isinstance(node_id, str)
                or not node_id.strip()
                or not isinstance(execution_id, str)
                or not execution_id.strip()
            ):
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            target_graph_id = graph_id
            target_node_id = node_id
        else:
            _validate_task_lease_scope(lease, tenant_id)
            if expected_fence is not None and expected_fence != lease.fence:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            if graph_id is not None and graph_id != lease.graph_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "recovery_graph_differs_from_lease"},
                )
            if node_id is not None and node_id != lease.node_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "recovery_node_differs_from_lease"},
                )
            target_graph_id = lease.graph_id
            target_node_id = lease.node_id

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            before = await self._event_state_in_transaction(transaction, target_graph_id)
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            graph_record = await transaction.get_record(self._graph_key(target_graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            current = next(
                (
                    node
                    for node in before.node_states
                    if node.node_id == target_node_id
                ),
                None,
            )
            if current is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            if current.status is TaskStatus.RECOVERY_REQUIRED:
                if lease is not None and current.fence != lease.fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                if expected_fence is not None and current.fence != expected_fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
                resolved_execution_id = _resolve_task_execution_id(
                    current.execution_id,
                    execution_id,
                )
                if (
                    current.error_code == error_code
                    and current.error_digest == error_digest
                    and current.execution_id == resolved_execution_id
                ):
                    return current
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
            now = await transaction.now()
            if lease is None:
                if (
                    current.status
                    not in {
                        TaskStatus.WAITING,
                        TaskStatus.READY,
                        TaskStatus.RUNNING,
                    }
                    or current.execution_id != execution_id
                    or (
                        current.status in {TaskStatus.READY, TaskStatus.RUNNING}
                        and expected_fence is None
                    )
                    or (
                        expected_fence is not None
                        and current.fence != expected_fence
                    )
                    or (
                        current.status is not TaskStatus.RUNNING
                        and (
                            current.owner is not None
                            or current.lease_expires_at is not None
                        )
                    )
                    or (
                        current.status is TaskStatus.RUNNING
                        and (
                            current.owner is None
                            or current.lease_expires_at is None
                        )
                    )
                ):
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
            else:
                _require_live_task_lease(current, lease, now)
            resolved_execution_id = _resolve_task_execution_id(
                current.execution_id,
                execution_id,
            )
            value = replace(
                current,
                status=TaskStatus.RECOVERY_REQUIRED,
                owner=None,
                lease_expires_at=None,
                next_attempt_at=None,
                occupies_concurrency=False,
                result_digest=None,
                error_code=error_code,
                error_digest=error_digest,
                execution_id=resolved_execution_id,
                error_origin=error_origin,
                safe_error_details=(
                    {} if safe_error_details is None else safe_error_details
                ),
            )
            next_nodes = tuple(
                value if node.node_id == target_node_id else node
                for node in before.node_states
            )
            await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )
            return value

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._node(target_graph_id, target_node_id, tenant_id)
            view, converged = await self._projection_readback(
                target_graph_id,
                tenant_id=tenant_id,
            )
            if (
                converged
                and view.status is TaskStatus.RECOVERY_REQUIRED
                and current.status is TaskStatus.RECOVERY_REQUIRED
                and (lease is None or current.fence == lease.fence)
                and (
                    expected_fence is None
                    or current.fence == expected_fence
                )
                and current.error_code == error_code
                and current.error_digest == error_digest
                and current.execution_id == execution_id
            ):
                return current
            if lease is not None and current.fence != lease.fence:
                raise AIError(ErrorCode.TASK_FENCE_STALE) from error
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_recovery_required",
                        "graph_id": target_graph_id,
                        "node_id": target_node_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def recover_graph(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        cancel_requested: bool = False,
        recovery_operation: OperationLedgerRecord | None = None,
        recovery_actor: Principal | None = None,
        linked_execution_ids: frozenset[str] = frozenset(),
    ) -> TaskGraphView:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not isinstance(cancel_requested, bool):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        if linked_execution_ids and (
                cancel_requested or recovery_operation is None or recovery_actor is None
                or recovery_actor.tenant_id != tenant_id
                or recovery_operation.request_digest != canonical_sha256({
                    "action": "task.recover", "principal": principal_identity_payload(recovery_actor),
                    "graph_id": graph_id,
                })):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        async def mutate(transaction: StateTransaction) -> TaskGraphView:
            before = await self._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if (
                _effective_graph_status(before.graph, before.node_states)
                is not TaskStatus.RECOVERY_REQUIRED
            ):
                raise AIError(ErrorCode.TASK_NOT_READY)
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if cancel_requested:
                return before.graph
            if linked_execution_ids:
                assert recovery_operation is not None
                await self._guard_graph_recovery_operation_in_transaction(transaction, graph_id, recovery_operation)
                eligible = {node.execution_id for node in before.node_states if node.status is TaskStatus.RECOVERY_REQUIRED}
                if not linked_execution_ids <= eligible:
                    raise AIError(ErrorCode.TASK_FENCE_STALE)
            cleared = tuple(
                (
                    replace(
                        node,
                        status=(
                            TaskStatus.READY
                            if node.execution_id is not None
                            else TaskStatus.PENDING
                        ),
                        owner=None,
                        lease_expires_at=None,
                        next_attempt_at=(
                            node.next_attempt_at
                            if node.execution_id is not None
                            else None
                        ),
                        occupies_concurrency=False,
                        result_digest=None,
                        error_code=None,
                        error_digest=None,
                        error_origin=None,
                        safe_error_details={},
                        recovery_operation_id=(recovery_operation.operation_id
                            if node.execution_id in linked_execution_ids and recovery_operation is not None else None),
                        recovery_actor=recovery_actor if node.execution_id in linked_execution_ids else None,
                    )
                    if (
                        node.status is TaskStatus.RECOVERY_REQUIRED
                        and not (
                            node.error_code
                            == ErrorCode.EXECUTION_START_UNKNOWN.value
                            and node.error_origin == "execution"
                            and node.execution_id is None
                            and node.safe_error_details.get("reason")
                            == "claimed_execution_unbound"
                        )
                    )
                    else node
                )
                for node in before.node_states
            )
            next_nodes = _reconciled_task_nodes(
                cleared,
                definitions={
                    node.node_id: node
                    for node in before.graph.nodes
                },
            )
            next_status = _isolated_graph_status(next_nodes, before.graph.nodes)
            return (await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                next_status,
            )).graph

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._projection_readback(
                graph_id,
                tenant_id=tenant_id,
            )
            if not linked_execution_ids and converged and (
                view.status is TaskStatus.RECOVERY_REQUIRED
                if cancel_requested
                else view.status is not TaskStatus.RECOVERY_REQUIRED
            ):
                return view
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_recover",
                        "graph_id": graph_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def requeue_recovery(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        expected_fence: int,
        execution_id: "str | None" = None,
        next_attempt_at: "datetime | None" = None,
    ) -> TaskGraphView:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (
            isinstance(expected_fence, bool)
            or not isinstance(expected_fence, int)
            or expected_fence < 1
            or (
                execution_id is not None
                and (not isinstance(execution_id, str) or not execution_id.strip())
            )
            or (
                next_attempt_at is not None
                and (
                    not isinstance(next_attempt_at, datetime)
                    or next_attempt_at.tzinfo is None
                )
            )
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskGraphView:
            before = await self._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            selected = next(
                (value for value in before.node_states if value.node_id == node_id),
                None,
            )
            if selected is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if (
                selected.status is not TaskStatus.RECOVERY_REQUIRED
                or selected.fence != expected_fence
                or selected.execution_id is None
                or (
                    execution_id is not None
                    and selected.execution_id != execution_id
                )
            ):
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            next_nodes = tuple(
                replace(
                    value,
                    status=TaskStatus.READY,
                    owner=None,
                    lease_expires_at=None,
                    execution_id=selected.execution_id,
                    result_digest=None,
                    error_code=None,
                    error_digest=None,
                    next_attempt_at=next_attempt_at,
                    occupies_concurrency=False,
                )
                if value.node_id == node_id
                else value
                for value in before.node_states
            )
            next_nodes = _reconciled_task_nodes(
                next_nodes,
                definitions={
                    node.node_id: node
                    for node in before.graph.nodes
                },
            )
            return (await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )).graph

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._projection_readback(
                graph_id,
                tenant_id=tenant_id,
            )
            if converged:
                current = next(
                    (
                        value
                        for value in await self.list_nodes(
                            graph_id,
                            tenant_id=tenant_id,
                        )
                        if value.node_id == node_id
                    ),
                    None,
                )
                if (
                    current is not None
                    and current.status is TaskStatus.READY
                    and current.fence == expected_fence
                    and current.execution_id is not None
                    and (
                        execution_id is None
                        or current.execution_id == execution_id
                    )
                    and current.next_attempt_at == next_attempt_at
                ):
                    return view
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_requeue_recovery",
                        "graph_id": graph_id,
                        "node_id": node_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def scheduler_state(self, graph_id: str, *, tenant_id: str) -> TaskGraphState:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        # Nested mutations can roll back after this call returns. Only committed
        # top-level reads may reuse or publish definitions across transactions.
        top_level = active_state_scope() is None
        cached = self._scheduler_definitions if top_level else None
        definitions = cached[1] if cached is not None and cached[0] == graph_id else None

        async def mutate(transaction: StateTransaction) -> TaskGraphState:
            before = await self._event_state_in_transaction(
                transaction, graph_id, definitions,
            )
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            now = await transaction.now()
            next_nodes = _reconciled_task_nodes(
                before.node_states,
                definitions={
                    node.node_id: node
                    for node in before.graph.nodes
                },
                now=now,
            )
            next_status = _isolated_graph_status(next_nodes, before.graph.nodes)
            applied = await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                next_status,
            )
            return self._graph_state_from_projection(applied)

        try:
            state = await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._projection_readback(
                graph_id,
                tenant_id=tenant_id,
            )
            if converged:
                state = await self.graph_state(
                    graph_id,
                    tenant_id=tenant_id,
                )
                if state is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "scheduler_graph_state_missing"},
                    )
            elif error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_reconcile",
                        "graph_id": graph_id,
                    },
                ) from error
            else:
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error
        if top_level:
            # Definitions are immutable within this repository's source lifetime;
            # expansion adds nodes and triggers a full definition read next time.
            if state.status in TERMINAL_TASK_STATUSES or state.status is TaskStatus.RECOVERY_REQUIRED:
                self._scheduler_definitions = None
            else:
                self._scheduler_definitions = (graph_id, state.nodes)
        return state

    async def cancel_node(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        execution_id: str,
        cancel_confirmed: bool = False,
        expected_fence: int | None = None,
    ) -> TaskGraphView:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not isinstance(node_id, str) or not node_id.strip():
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not isinstance(cancel_confirmed, bool):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if expected_fence is not None and (
            isinstance(expected_fence, bool)
            or not isinstance(expected_fence, int)
            or expected_fence < 1
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskGraphView:
            before = await self._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            definitions = {node.node_id: node for node in before.graph.nodes}
            definition = definitions.get(node_id)
            current = next(
                (node for node in before.node_states if node.node_id == node_id),
                None,
            )
            if definition is None or current is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if current.execution_id != execution_id:
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT)
            if expected_fence is not None and current.fence != expected_fence:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            if current.status in TERMINAL_TASK_STATUSES:
                return before.graph
            if (
                current.status is TaskStatus.RECOVERY_REQUIRED
                and not cancel_confirmed
            ):
                return before.graph
            if not cancel_confirmed:
                code = ErrorCode.TASK_EFFECT_UNKNOWN.value
                value = replace(
                    current,
                    status=TaskStatus.RECOVERY_REQUIRED,
                    owner=None,
                    lease_expires_at=None,
                    next_attempt_at=None,
                    occupies_concurrency=False,
                    result_digest=None,
                    error_code=code,
                    error_digest=canonical_sha256(
                        {
                            "graph_id": graph_id,
                            "node_id": node_id,
                            "code": code,
                        }
                    ),
                    error_origin="execution",
                    safe_error_details={},
                )
                next_nodes = tuple(
                    value if node.node_id == node_id else node
                    for node in before.node_states
                )
            else:
                value = replace(
                    current,
                    status=TaskStatus.CANCELLED,
                    owner=None,
                    lease_expires_at=None,
                    next_attempt_at=None,
                    occupies_concurrency=False,
                    result_digest=None,
                    error_code=None,
                    error_digest=None,
                )
                next_nodes = _reconciled_task_nodes(
                    tuple(
                        value if node.node_id == node_id else node
                        for node in before.node_states
                    ),
                    definitions={
                        node.node_id: node
                        for node in before.graph.nodes
                    },
                )
            return (await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )).graph

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            state = await self.graph_state(graph_id, tenant_id=tenant_id)
            if state is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "cancelled_graph_state_missing"},
                ) from error
            current = next(
                (node for node in state.node_states if node.node_id == node_id),
                None,
            )
            if current is None or current.execution_id != execution_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "cancelled_node_missing_or_execution_mismatch"},
                ) from error
            if current.status in {
                TaskStatus.CANCELLED,
                TaskStatus.RECOVERY_REQUIRED,
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
            }:
                if expected_fence is not None and current.fence != expected_fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE) from error
                return TaskGraphView(
                    state.graph_id,
                    state.status,
                    state.nodes,
                )
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_node_cancel",
                        "graph_id": graph_id,
                        "node_id": node_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def cancel_graph(self, graph_id: str, *, tenant_id: str) -> TaskGraphView:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        async def mutate(transaction: StateTransaction) -> TaskGraphView:
            before = await self._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            definitions = {
                node.node_id: node for node in before.graph.nodes
            }
            next_values: list[TaskNodeView] = []
            for node in before.node_states:
                definition = definitions.get(node.node_id)
                if definition is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "node_claim_definition_missing"},
                    )
                if node.status is TaskStatus.RECOVERY_REQUIRED:
                    if (
                        node.execution_id is None
                        and node.error_origin == "node"
                        and node.error_code == ErrorCode.TASK_INPUT_PROJECTION_FAILED.value
                    ):
                        next_values.append(replace(
                            node, status=TaskStatus.CANCELLED,
                            error_code=None, error_digest=None, error_origin=None,
                            safe_error_details={},
                        ))
                        continue
                    next_values.append(node)
                    continue
                if node.status in TERMINAL_TASK_STATUSES:
                    next_values.append(node)
                    continue
                if (
                    node.status in {TaskStatus.PENDING, TaskStatus.READY}
                    and node.execution_id is None
                ):
                    if node.fence == 0:
                        next_values.append(
                            replace(
                                node,
                                status=TaskStatus.CANCELLED,
                                owner=None,
                                lease_expires_at=None,
                                next_attempt_at=None,
                                occupies_concurrency=False,
                            )
                        )
                    else:
                        code = ErrorCode.EXECUTION_START_UNKNOWN.value
                        next_values.append(
                            replace(
                                node,
                                status=TaskStatus.RECOVERY_REQUIRED,
                                owner=None,
                                lease_expires_at=None,
                                next_attempt_at=None,
                                occupies_concurrency=False,
                                result_digest=None,
                                error_code=code,
                                error_digest=canonical_sha256(
                                    {
                                        "graph_id": graph_id,
                                        "node_id": node.node_id,
                                        "code": code,
                                    }
                                ),
                                error_origin="execution",
                                safe_error_details={
                                    "phase": "task_cancel",
                                    "reason": "claimed_execution_unbound",
                                },
                            )
                        )
                    continue
                next_values.append(node)
            next_nodes = tuple(next_values)
            isolated = _isolated_graph_status(next_nodes, before.graph.nodes)
            next_status = (
                TaskStatus.CANCELLED
                if (
                    isolated is not TaskStatus.RECOVERY_REQUIRED
                    and all(
                        value.status in TERMINAL_TASK_STATUSES
                        for value in next_nodes
                    )
                    and any(
                        value.status is TaskStatus.CANCELLED
                        for value in next_nodes
                    )
                )
                else isolated
            )
            return (await self._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                next_status,
            )).graph

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._projection_readback(
                graph_id,
                tenant_id=tenant_id,
            )
            if converged and view.status in {
                TaskStatus.CANCELLED,
                TaskStatus.RECOVERY_REQUIRED,
            }:
                return view
            if view.status in {
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
                TaskStatus.BLOCKED,
            }:
                return view
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_cancel",
                        "graph_id": graph_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def claim(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        owner: str,
        lease_seconds: int,
    ) -> TaskLease:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        validate_lease_owner(owner)
        validate_lease_seconds(lease_seconds)
        expected_fence: int | None = None

        async def mutate(transaction: StateTransaction) -> TaskLease:
            nonlocal expected_fence
            graph_key = self._graph_key(graph_id)
            node_key = self._state_key(graph_id, node_id)
            definition_key = self._definition_key(graph_id, node_id)
            records = await transaction.get_records(
                (graph_key, node_key, definition_key, self._admission_key(graph_id))
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_NOT_READY)
            self._validate_graph_record(graph_record, graph_id)
            self._validate_state_record(node_record, graph_id, node_id)
            graph = await self._decode(graph_record, TaskGraphView)
            _require_canonical_graph_status(graph.status)
            if graph.status in TERMINAL_TASK_STATUSES | {
                TaskStatus.RECOVERY_REQUIRED
            }:
                raise AIError(ErrorCode.TASK_NOT_READY)
            definition_record = records.get(definition_key)
            if definition_record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "claim_node_definition_record_missing"},
                )
            definition = await self._decode(definition_record, TaskNode)
            self._validate_definition_record(definition_record, graph_id, definition.node_id)
            node = replace(
                await self._decode(node_record, TaskNodeView),
                dependencies=definition.dependencies,
            )
            pending_operations = await transaction.list_operations(
                OperationQuery(
                    stream_key=stream_key(
                        self._namespace,
                        self._tenant_id,
                        self._domain.value,
                        "operation",
                        [ResourceKind.TASK_GRAPH.value, graph_id],
                    ),
                    states=frozenset(
                        {
                            OperationStatus.PENDING.value,
                            OperationStatus.RUNNING.value,
                            OperationStatus.EFFECT_UNKNOWN.value,
                        }
                    ),
                    limit=_MAX_PENDING_TASK_OPERATIONS + 1,
                )
            )
            if len(pending_operations) > _MAX_PENDING_TASK_OPERATIONS:
                raise AIError(ErrorCode.TOO_MANY_PENDING_OPERATIONS)
            for stored_operation in pending_operations:
                operation = _decode_operation(stored_operation, namespace=self._namespace, tenant_id=self._tenant_id, domain=self._domain)
                if (
                    operation.operation_kind is OperationKind.TASK_CANCEL
                    and (
                        operation.execution_id is None
                        or operation.execution_id == node.execution_id
                    )
                ):
                    raise AIError(ErrorCode.TASK_NOT_READY)
            if (
                graph.graph_id != graph_id
                or node.graph_id != graph_id
                or node.node_id != node_id
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "graph_or_node_claim_identity_mismatch"},
                )
            dependency_keys = tuple(
                self._state_key(graph_id, dependency)
                for dependency in definition.dependencies
            )
            dependency_records = await transaction.get_records(dependency_keys)
            dependencies: dict[str, TaskNodeView] = {}
            for dependency, key in zip(definition.dependencies, dependency_keys):
                record = dependency_records.get(key)
                if record is None:
                    definition_record = await transaction.get_record(
                        self._definition_key(graph_id, dependency)
                    )
                    if definition_record is None:
                        raise AIError(ErrorCode.TASK_DAG_INVALID)
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "dependency_node_state_record_missing"},
                    )
                self._validate_state_record(record, graph_id, dependency)
                value = await self._decode(record, TaskNodeView)
                if value.graph_id != graph_id or value.node_id != dependency:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "dependency_graph_or_node_identity_mismatch"},
                    )
                dependencies[dependency] = value
            now = await transaction.now()
            limits = await self._graph_limits_in_transaction(transaction, graph_id)
            active = 0
            active_records = await transaction.list_records(
                RecordQuery(
                    parent_key=self._state_parent(graph_id),
                    kind="task_node_state",
                    states=frozenset({TaskStatus.RUNNING.value, TaskStatus.WAITING.value}),
                )
            )
            for record in active_records:
                current = await self._decode(record, TaskNodeView)
                self._validate_state_record(record, graph_id, current.node_id)
                if (
                    current.status is TaskStatus.WAITING
                    and current.occupies_concurrency
                ):
                    active += 1
                    continue
                if current.status is not TaskStatus.RUNNING:
                    continue
                if (
                    current.owner is None
                    or current.fence < 1
                    or current.lease_expires_at is None
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "running_node_missing_valid_lease"},
                    )
                if current.lease_expires_at > now:
                    active += 1
            if active >= limits.max_concurrency:
                raise AIError(ErrorCode.TASK_NOT_READY)
            expired = node.lease_expires_at is not None and node.lease_expires_at <= now
            if (
                node.status is TaskStatus.RUNNING
                and node.owner not in {None, owner}
                and not expired
            ):
                raise AIError(ErrorCode.TASK_OWNER_CONFLICT)
            dependency_status = definition.dependency_status(
                {
                    dependency: dependencies[dependency].status
                    for dependency in definition.dependencies
                }
            )
            if node.status not in {TaskStatus.PENDING, TaskStatus.READY} and not (
                node.status is TaskStatus.RUNNING and expired
            ):
                raise AIError(ErrorCode.TASK_NOT_READY)
            if (
                node.status is TaskStatus.READY
                and node.next_attempt_at is not None
                and node.next_attempt_at > now
            ):
                raise AIError(ErrorCode.TASK_NOT_READY)
            if (
                dependency_status is not TaskStatus.READY
            ):
                raise AIError(ErrorCode.TASK_NOT_READY)
            expected_fence = node.fence + 1
            expires = now + timedelta(seconds=lease_seconds)
            value = replace(
                node,
                status=TaskStatus.RUNNING,
                owner=owner,
                fence=expected_fence,
                lease_expires_at=expires,
                next_attempt_at=None,
                occupies_concurrency=False,
            )
            await self._update_node_in_transaction(transaction, node, value, node_record, graph_record)
            return TaskLease(
                graph_id,
                node_id,
                tenant_id,
                owner,
                expected_fence,
                expires,
                value.execution_id,
                value.recovery_operation_id,
                value.recovery_actor,
            )

        try:
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._node(graph_id, node_id, tenant_id)
            if current.status is TaskStatus.RUNNING:
                if current.owner != owner:
                    raise AIError(ErrorCode.TASK_OWNER_CONFLICT) from error
                if expected_fence is None or current.fence != expected_fence:
                    raise AIError(ErrorCode.TASK_FENCE_STALE) from error
                if current.lease_expires_at is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "claimed_node_lease_expiry_missing"},
                    ) from error
                return TaskLease(
                    graph_id,
                    node_id,
                    tenant_id,
                    owner,
                    current.fence,
                    current.lease_expires_at,
                    current.execution_id,
                    current.recovery_operation_id,
                    current.recovery_actor,
                )
            if current.status in TERMINAL_TASK_STATUSES or current.status is TaskStatus.RECOVERY_REQUIRED:
                raise AIError(ErrorCode.TASK_NOT_READY) from error
            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "task_claim",
                        "graph_id": graph_id,
                        "node_id": node_id,
                    },
                ) from error
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error

    async def register_cancel_request(
        self,
        operation: OperationLedgerInput,
    ) -> tuple[OperationLedgerRecord, bool]:
        if operation.tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (
            operation.resource_kind is not ResourceKind.TASK_GRAPH
            or operation.operation_kind is not OperationKind.TASK_CANCEL
            or operation.status is not OperationStatus.PENDING
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(
            transaction: StateTransaction,
        ) -> tuple[OperationLedgerRecord, bool]:
            graph_key = self._graph_key(operation.resource_id)
            graph_record = await transaction.get_record(graph_key)
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            self._validate_graph_record(graph_record, operation.resource_id)
            if (
                await transaction.guard_record(
                    graph_key,
                    expected_storage_revision=graph_record.storage_revision,
                )
                is None
            ):
                raise _TaskEventAppendConflict()
            return await _append_operation(transaction, self, operation)

        return await self._mutate_with_event_retry(mutate)

    async def _terminal_state_in_transaction(
        self,
        transaction: StateTransaction,
        graph_record: StoredRecord,
        graph_id: str,
        node_id: str,
    ) -> _TaskEventState:
        header = await self._decode(graph_record, TaskGraphView)
        _require_canonical_graph_status(header.status)
        state_records = await transaction.list_records(
            RecordQuery(
                parent_key=self._state_parent(graph_id),
                kind="task_node_state",
            )
        )
        states: list[TaskNodeView] = []
        definition_ids = {node_id}
        for record in state_records:
            value = await self._decode(record, TaskNodeView)
            self._validate_state_record(record, graph_id, value.node_id)
            states.append(value)
            if value.status in {TaskStatus.FAILED, TaskStatus.BLOCKED}:
                definition_ids.add(value.node_id)
        definition_keys = tuple(
            self._definition_key(graph_id, definition_id)
            for definition_id in sorted(definition_ids)
        )
        definition_records: dict[bytes, StoredRecord] = {}
        for offset in range(0, len(definition_keys), _TASK_NODE_READ_BATCH_SIZE):
            definition_records.update(await transaction.get_records(
                definition_keys[offset:offset + _TASK_NODE_READ_BATCH_SIZE],
            ))
        definitions: dict[str, TaskNode] = {}
        for definition_id, key in zip(sorted(definition_ids), definition_keys):
            record = definition_records.get(key)
            if record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "terminal_node_state_record_missing"},
                )
            definition = await self._decode(record, TaskNode)
            self._validate_definition_record(record, graph_id, definition.node_id)
            definitions[definition_id] = definition
        summary = _TaskSummary.read(graph_record)
        scope = active_state_scope()
        if summary is not None and (scope is None or not scope.writable):
            summary.validate(tuple(states), tuple(definitions.values()))
        return _TaskEventState(
            replace(header, nodes=tuple(definitions.values())),
            tuple(
                replace(value, dependencies=definitions[value.node_id].dependencies)
                if value.node_id == node_id else value
                for value in states
            ),
        )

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
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not _is_sha256(result_digest):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if lease is None:
            if (
                not isinstance(graph_id, str)
                or not graph_id.strip()
                or not isinstance(node_id, str)
                or not node_id.strip()
            ):
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            target_graph_id = graph_id
            target_node_id = node_id
        else:
            _validate_task_lease_scope(lease, tenant_id)
            if graph_id is not None and graph_id != lease.graph_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "completion_graph_differs_from_lease"},
                )
            if node_id is not None and node_id != lease.node_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "completion_node_differs_from_lease"},
                )
            target_graph_id = lease.graph_id
            target_node_id = lease.node_id
        try:
            expanded = tuple(expanded_nodes)
        except TypeError as error:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
        if any(not isinstance(node, TaskNode) for node in expanded):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskTerminalRecord:
            graph_key = self._graph_key(target_graph_id)
            node_key = self._state_key(target_graph_id, target_node_id)
            result_key = self._result_key(target_graph_id, target_node_id)
            records = await transaction.get_records(
                (
                    graph_key, node_key, result_key,
                    self._definition_key(target_graph_id, target_node_id),
                ),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_graph_record(graph_record, target_graph_id)
            self._validate_state_record(node_record, target_graph_id, target_node_id)
            summary = _TaskSummary.read(graph_record)
            if expanded:
                before = await self._event_state_in_transaction(
                    transaction, target_graph_id,
                )
            elif summary is not None:
                definition_record = records.get(self._definition_key(target_graph_id, target_node_id))
                if definition_record is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "completion_target_node_definition_missing"},
                    )
                self._validate_definition_record(definition_record, target_graph_id, target_node_id)
                definition = await self._decode(definition_record, TaskNode)
                header = await self._decode(graph_record, TaskGraphView)
                _require_canonical_graph_status(header.status)
                target = replace(await self._decode(node_record, TaskNodeView), dependencies=definition.dependencies)
                if header.graph_id != target_graph_id or target.graph_id != target_graph_id or target.node_id != target_node_id or definition.node_id != target_node_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "completion_graph_or_node_identity_mismatch"},
                    )
                before = _TaskEventState(replace(header, nodes=(definition,)), (target,))
            else:
                before = await self._terminal_state_in_transaction(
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
                self._validate_result_record(
                    current_result_record,
                    target_graph_id,
                    target_node_id,
                )
                current_result = await self._decode(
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
                limits = await self._graph_limits_in_transaction(
                    transaction,
                    target_graph_id,
                )
                added = _validate_expansion(
                    TaskGraph(target_graph_id, before.graph.nodes),
                    target_node_id,
                    expanded,
                    limits,
                )
            next_nodes = tuple(
                sorted((*before.graph.nodes, *added), key=lambda value: value.node_id)
            )
            state_by_id = {
                value.node_id: value for value in before.node_states
            }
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
            state_by_id[target_node_id] = source_value
            added_ids = {value.node_id for value in added}
            definitions_by_id = {value.node_id: value for value in next_nodes}
            for added_node_id in (
                TaskGraph(target_graph_id, next_nodes).topological_order() if added else ()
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
                    target_graph_id,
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
            after_states = tuple(state_by_id.values())
            summary = (
                await self._transition_summary_in_transaction(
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
                self, graph_record, replace(before.graph, status=after_status),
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
                            self._stored(
                                "task_node_definition",
                                (target_graph_id, value.node_id),
                                value,
                                parent=self._definition_parent(target_graph_id),
                            ),
                            self._stored(
                                "task_node_state",
                                (target_graph_id, value.node_id),
                                state_by_id[value.node_id],
                                parent=self._state_parent(target_graph_id),
                                state=state_by_id[value.node_id].status.value,
                            ),
                        )
                    )
                )
            await transaction.insert_record(
                self._stored(
                    "task_result",
                    (target_graph_id, target_node_id),
                    result_to_insert,
                    scope=self._result_scope(target_graph_id),
                    parent=self._result_parent(target_graph_id),
                )
            )
            replacements.append(await self._node_replacement(node, source_value, node_record))
            await transaction.replace_records(tuple(replacements))
            await _append_task_events(
                transaction,
                namespace=self._namespace,
                tenant_id=self._tenant_id,
                domain=self._domain.value,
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
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            if lease is None:
                current = await self._node(target_graph_id, target_node_id, tenant_id)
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
            return await self._classify_terminal_readback(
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
        if tenant_id != self._tenant_id:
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
        if lease is None:
            if (
                not isinstance(graph_id, str)
                or not graph_id.strip()
                or not isinstance(node_id, str)
                or not node_id.strip()
            ):
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            target_graph_id = graph_id
            target_node_id = node_id
        else:
            _validate_task_lease_scope(lease, tenant_id)
            if graph_id is not None and graph_id != lease.graph_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "failed_graph_differs_from_lease"},
                )
            if node_id is not None and node_id != lease.node_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "failed_node_differs_from_lease"},
                )
            target_graph_id = lease.graph_id
            target_node_id = lease.node_id

        async def mutate(transaction: StateTransaction) -> TaskTerminalRecord:
            graph_key = self._graph_key(target_graph_id)
            node_key = self._state_key(target_graph_id, target_node_id)
            records = await transaction.get_records(
                (graph_key, node_key, self._definition_key(target_graph_id, target_node_id)),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._validate_graph_record(graph_record, target_graph_id)
            self._validate_state_record(node_record, target_graph_id, target_node_id)
            before = await self._terminal_state_in_transaction(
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
                self, graph_record, replace(before.graph, status=after_status),
            ))
            if not await transaction.replace_record(
                _with_task_event_head(graph_projection, previous_sequence + len(event_drafts)),
                expected_storage_revision=graph_record.storage_revision,
            ):
                raise _TaskEventAppendConflict()
            previous_summary = _TaskSummary.read(graph_record)
            if previous_summary is not None:
                previous_summary.validate(before.node_states, before.graph.nodes)
            node_replacement = await self._node_replacement(node, value, node_record)
            await transaction.replace_records((node_replacement,))
            await _append_task_events(
                transaction,
                namespace=self._namespace,
                tenant_id=self._tenant_id,
                domain=self._domain.value,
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
            return await self._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            if lease is None:
                current = await self._node(target_graph_id, target_node_id, tenant_id)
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
            return await self._classify_terminal_readback(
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

    async def _classify_terminal_readback(
        self,
        lease: TaskLease,
        *,
        tenant_id: str,
        status: TaskStatus,
        execution_id: str | None,
        result_digest: str | None,
        error_code: str | None,
        error_digest: str | None,
        error_origin: str | None,
        safe_error_details: Mapping[str, JsonValue],
        conflict: AIError,
    ) -> TaskTerminalRecord:
        current = await self._node(lease.graph_id, lease.node_id, tenant_id)
        if current.fence != lease.fence:
            raise AIError(ErrorCode.TASK_FENCE_STALE) from conflict
        if current.status is status:
            if (
                current.result_digest != result_digest
                or current.error_code != error_code
                or current.error_digest != error_digest
                or status is TaskStatus.FAILED and (
                    current.error_origin != error_origin
                    or dict(current.safe_error_details) != safe_error_details
                )
                or (execution_id is not None and current.execution_id != execution_id)
            ):
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT) from conflict
            if status is TaskStatus.SUCCEEDED:
                results = await self.get_results(
                    lease.graph_id,
                    (lease.node_id,),
                    tenant_id=tenant_id,
                )
                result = results.get(lease.node_id)
                if result is not None and result.result_digest != current.result_digest:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "terminal_readback_result_digest_mismatch"},
                    ) from conflict
                if result is None or result.execution_id != current.execution_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "terminal_readback_result_missing_or_execution_mismatch"},
                    ) from conflict
            return TaskTerminalRecord(
                lease.node_id,
                lease.owner,
                lease.fence,
                status,
                result_digest,
                error_code,
                error_digest,
                execution_id=current.execution_id,
            )
        if current.status in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
            TaskStatus.BLOCKED,
            TaskStatus.RECOVERY_REQUIRED,
        }:
            raise AIError(ErrorCode.TASK_TERMINAL_CONFLICT) from conflict
        if current.owner != lease.owner:
            raise AIError(ErrorCode.TASK_FENCE_STALE) from conflict
        if conflict.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={
                    "phase": "task_terminal_commit",
                    "graph_id": lease.graph_id,
                    "node_id": lease.node_id,
                },
            ) from conflict
        raise AIError(ErrorCode.STORAGE_CONFLICT) from conflict

    async def _projection_readback(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> tuple[TaskGraphView, bool]:
        if tenant_id != self._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        async def read(transaction: StateTransaction) -> tuple[TaskGraphView, bool]:
            graph_key = self._graph_key(graph_id)
            records = await transaction.get_records((graph_key,))
            graph_record = records.get(graph_key)
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            self._validate_graph_record(graph_record, graph_id)
            header = await self._decode(graph_record, TaskGraphView)
            if header.graph_id != graph_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "task_state_store", "reason": "projection_readback_header_identity_mismatch"},
                )
            _require_canonical_graph_status(header.status)
            state = await self._event_state_in_transaction(transaction, graph_id)
            if state is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            status = _effective_graph_status(state.graph, state.node_states)
            graph_state = TaskGraphState(
                state.graph.graph_id,
                status,
                state.graph.nodes,
                state.node_states,
            )
            view = TaskGraphView(
                graph_state.graph_id,
                graph_state.status,
                graph_state.nodes,
            )
            graph_converged = (
                header.status is graph_state.status
                and graph_record.state == graph_state.status.value
            )
            return view, graph_converged

        try:
            return await self.state_store.read(read)
        except (KeyError, ValueError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "task_state_store", "reason": "projection_readback_invalid_data"},
            ) from error








__all__ = ["TaskRepositoryImpl"]
