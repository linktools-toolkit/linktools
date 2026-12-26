#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task graph lease lifecycle commands."""

from dataclasses import replace
from datetime import datetime, timedelta
from ..core import (
    OperationKind,
    OperationStatus,
    ResourceKind,
    TERMINAL_TASK_STATUSES,
    TaskStatus,
    validate_lease_owner,
    validate_lease_seconds,
)
from ..errors import AIError, ErrorCode
from ..task import (
    TaskGraphView,
    TaskLease,
    TaskNode,
    TaskNodeView,
)
from .state import (
    RecordLeaseTransition,
    OperationQuery,
    RecordQuery,
    StateTransaction,
    stream_key,
)
from ._repository_common import decode_operation as _decode_operation
from ._task_repository_contracts import (
    _COMMIT_READBACK_CODES,
    _require_live_task_lease,
    _validate_task_lease_scope,
)
from ._task_state import (
    _isolated_graph_status,
    _require_canonical_graph_status,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._task_repository import TaskRepositoryImpl

_MAX_PENDING_TASK_OPERATIONS = 64


class _TaskGraphLeaseCommands:
    """Own task lease claim, renewal, binding, retry and transfer transitions."""

    def __init__(self, repository: "TaskRepositoryImpl") -> None:
        self._repository = repository

    async def renew(
        self, lease: TaskLease, *, tenant_id: str, lease_seconds: int
    ) -> TaskLease:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        validate_lease_seconds(lease_seconds)

        async def mutate(transaction: StateTransaction) -> TaskLease:
            records = await transaction.get_records(
                (
                    self._repository._graph_key(lease.graph_id),
                    self._repository._state_key(lease.graph_id, lease.node_id),
                    self._repository._definition_key(lease.graph_id, lease.node_id),
                )
            )
            graph_record = records.get(self._repository._graph_key(lease.graph_id))
            node_record = records.get(self._repository._state_key(lease.graph_id, lease.node_id))
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._repository._validate_graph_record(graph_record, lease.graph_id)
            self._repository._validate_state_record(node_record, lease.graph_id, lease.node_id)
            node = await self._repository._node_in_transaction(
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
            return await self._repository._store.mutate(mutate)
        except AIError as error:
            if error.code is ErrorCode.STORAGE_CONFLICT:
                raise AIError(ErrorCode.TASK_FENCE_STALE) from error
            raise

    async def require_unbound_task_lease(self, lease: TaskLease) -> None:
        _validate_task_lease_scope(lease, self._repository._tenant_id)

        async def read(transaction: StateTransaction) -> None:
            record = await transaction.get_record(self._repository._state_key(lease.graph_id, lease.node_id))
            if record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._repository._validate_state_record(record, lease.graph_id, lease.node_id)
            node = await self._repository._decode(record, TaskNodeView)
            _require_live_task_lease(node, lease, await transaction.now())
            if node.execution_id is not None:
                raise AIError(ErrorCode.TASK_RESULT_CONFLICT)

        await self._repository.state_store.read(read)

    async def bind_execution(
        self,
        lease: TaskLease,
        *,
        tenant_id: str,
        execution_id: str,
    ) -> TaskNodeView:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            graph_key = self._repository._graph_key(lease.graph_id)
            node_key = self._repository._state_key(lease.graph_id, lease.node_id)
            records = await transaction.get_records(
                (graph_key, node_key, self._repository._definition_key(lease.graph_id, lease.node_id)),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._repository._validate_graph_record(graph_record, lease.graph_id)
            self._repository._validate_state_record(node_record, lease.graph_id, lease.node_id)
            node = await self._repository._node_in_transaction(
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
            await self._repository._update_node_in_transaction(transaction, node, value, node_record, graph_record)
            return value

        return await self._repository._mutate_with_event_retry(mutate)

    async def handoff_execution(
        self,
        lease: TaskLease,
        *,
        tenant_id: str,
        execution_id: str,
        occupies_concurrency: bool = True,
    ) -> TaskNodeView:
        _validate_task_lease_scope(lease, tenant_id)
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be a non-empty string")
        if not isinstance(occupies_concurrency, bool):
            raise TypeError("occupies_concurrency must be bool")

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            graph_key = self._repository._graph_key(lease.graph_id)
            node_key = self._repository._state_key(lease.graph_id, lease.node_id)
            records = await transaction.get_records(
                (graph_key, node_key, self._repository._definition_key(lease.graph_id, lease.node_id)),
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            self._repository._validate_graph_record(graph_record, lease.graph_id)
            self._repository._validate_state_record(node_record, lease.graph_id, lease.node_id)
            node = await self._repository._node_in_transaction(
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
            await self._repository._update_node_in_transaction(transaction, node, value, node_record, graph_record)
            return value

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._repository._node(lease.graph_id, lease.node_id, tenant_id)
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
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if (
            not isinstance(execution_id, str)
            or not execution_id.strip()
            or not isinstance(next_attempt_at, datetime)
            or next_attempt_at.tzinfo is None
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        async def mutate(transaction: StateTransaction) -> TaskNodeView:
            before = await self._repository._event_state_in_transaction(transaction, lease.graph_id)
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            graph_record = await transaction.get_record(self._repository._graph_key(lease.graph_id))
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
            await self._repository._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )
            return value

        return await self._repository._mutate_with_event_retry(mutate)

    async def mark_bound_graph_deferred_ready_in_transaction(
        self, transaction: StateTransaction, *, graph_id: str, node_id: str, expected_fence: int, execution_id: str,
    ) -> None:
        """Queue the exact passive node only after the paired deferred receipts were proved."""
        if type(expected_fence) is not int or expected_fence < 1:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        graph_key = self._repository._graph_key(graph_id)
        node_key = self._repository._state_key(graph_id, node_id)
        records = await transaction.get_records((graph_key, node_key))
        graph_record, node_record = records.get(graph_key), records.get(node_key)
        if graph_record is None or node_record is None:
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        self._repository._validate_graph_record(graph_record, graph_id)
        self._repository._validate_state_record(node_record, graph_id, node_id)
        node = await self._repository._decode(node_record, TaskNodeView)
        if (node.graph_id != graph_id or node.node_id != node_id or node.execution_id != execution_id
                or node.status is not TaskStatus.WAITING or node.fence != expected_fence
                or node.owner is not None or node.lease_expires_at is not None):
            raise AIError(ErrorCode.TASK_FENCE_STALE)
        value = replace(node, status=TaskStatus.READY, occupies_concurrency=False, next_attempt_at=None)
        await self._repository._update_node_in_transaction(transaction, node, value, node_record, graph_record)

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
        if tenant_id != self._repository._tenant_id:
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
            before = await self._repository._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            graph_record = await transaction.get_record(self._repository._graph_key(graph_id))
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
            await self._repository._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )
            return value

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._repository._node(graph_id, node_id, tenant_id)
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

    async def claim(
        self,
        graph_id: str,
        node_id: str,
        *,
        tenant_id: str,
        owner: str,
        lease_seconds: int,
    ) -> TaskLease:
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        validate_lease_owner(owner)
        validate_lease_seconds(lease_seconds)
        expected_fence: int | None = None

        async def mutate(transaction: StateTransaction) -> TaskLease:
            nonlocal expected_fence
            graph_key = self._repository._graph_key(graph_id)
            node_key = self._repository._state_key(graph_id, node_id)
            definition_key = self._repository._definition_key(graph_id, node_id)
            records = await transaction.get_records(
                (graph_key, node_key, definition_key, self._repository._admission_key(graph_id))
            )
            graph_record = records.get(graph_key)
            node_record = records.get(node_key)
            if graph_record is None or node_record is None:
                raise AIError(ErrorCode.TASK_NOT_READY)
            self._repository._validate_graph_record(graph_record, graph_id)
            self._repository._validate_state_record(node_record, graph_id, node_id)
            graph = await self._repository._decode(graph_record, TaskGraphView)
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
            definition = await self._repository._decode(definition_record, TaskNode)
            self._repository._validate_definition_record(definition_record, graph_id, definition.node_id)
            node = replace(
                await self._repository._decode(node_record, TaskNodeView),
                dependencies=definition.dependencies,
            )
            pending_operations = await transaction.list_operations(
                OperationQuery(
                    stream_key=stream_key(
                        self._repository._namespace,
                        self._repository._tenant_id,
                        self._repository._domain.value,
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
                operation = _decode_operation(stored_operation, namespace=self._repository._namespace, tenant_id=self._repository._tenant_id, domain=self._repository._domain)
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
                self._repository._state_key(graph_id, dependency)
                for dependency in definition.dependencies
            )
            dependency_records = await transaction.get_records(dependency_keys)
            dependencies: dict[str, TaskNodeView] = {}
            for dependency, key in zip(definition.dependencies, dependency_keys):
                record = dependency_records.get(key)
                if record is None:
                    definition_record = await transaction.get_record(
                        self._repository._definition_key(graph_id, dependency)
                    )
                    if definition_record is None:
                        raise AIError(ErrorCode.TASK_DAG_INVALID)
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "dependency_node_state_record_missing"},
                    )
                self._repository._validate_state_record(record, graph_id, dependency)
                value = await self._repository._decode(record, TaskNodeView)
                if value.graph_id != graph_id or value.node_id != dependency:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "task_state_store", "reason": "dependency_graph_or_node_identity_mismatch"},
                    )
                dependencies[dependency] = value
            now = await transaction.now()
            limits = await self._repository._graph_limits_in_transaction(transaction, graph_id)
            active = 0
            active_records = await transaction.list_records(
                RecordQuery(
                    parent_key=self._repository._state_parent(graph_id),
                    kind="task_node_state",
                    states=frozenset({TaskStatus.RUNNING.value, TaskStatus.WAITING.value}),
                )
            )
            for record in active_records:
                current = await self._repository._decode(record, TaskNodeView)
                self._repository._validate_state_record(record, graph_id, current.node_id)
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
            await self._repository._update_node_in_transaction(transaction, node, value, node_record, graph_record)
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
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            current = await self._repository._node(graph_id, node_id, tenant_id)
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
