#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task graph durable control transitions: cancellation and recovery."""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from ..core import (
    JsonValue,
    OperationKind,
    OperationLedgerInput,
    OperationLedgerRecord,
    OperationStatus,
    Principal,
    ResourceKind,
    TERMINAL_TASK_STATUSES,
    TaskStatus,
    canonical_sha256,
    principal_identity_payload,
)
from ..errors import AIError, ErrorCode
from ..task import (
    TaskGraphView,
    TaskLease,
    TaskNodeView,
)
from .repositories import append_operation as _append_operation
from .state import StateTransaction
from ._task_events import _TaskEventAppendConflict
from ._task_state import (
    _effective_graph_status,
    _is_sha256,
    _isolated_graph_status,
    _reconciled_task_nodes,
)
from typing import TYPE_CHECKING
from ._task_repository_contracts import (
    _COMMIT_READBACK_CODES,
    _require_live_task_lease,
    _resolve_task_execution_id,
    _validate_task_lease_scope,
)

if TYPE_CHECKING:
    from ._task_repository import TaskRepositoryImpl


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


class _TaskGraphControlCommands:
    """Own durable cancellation and recovery transitions; share the repository transaction authority."""

    def __init__(self, repository: "TaskRepositoryImpl") -> None:
        self._repository = repository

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
        if tenant_id != self._repository._tenant_id:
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
            before = await self._repository._event_state_in_transaction(transaction, target_graph_id)
            if before is None:
                raise AIError(ErrorCode.TASK_FENCE_STALE)
            graph_record = await transaction.get_record(self._repository._graph_key(target_graph_id))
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
            current = await self._repository._node(target_graph_id, target_node_id, tenant_id)
            view, converged = await self._repository._projection_readback(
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
        if tenant_id != self._repository._tenant_id:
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
            before = await self._repository._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if (
                _effective_graph_status(before.graph, before.node_states)
                is not TaskStatus.RECOVERY_REQUIRED
            ):
                raise AIError(ErrorCode.TASK_NOT_READY)
            graph_record = await transaction.get_record(self._repository._graph_key(graph_id))
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            if cancel_requested:
                return before.graph
            if linked_execution_ids:
                assert recovery_operation is not None
                await self._repository._guard_graph_recovery_operation_in_transaction(transaction, graph_id, recovery_operation)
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
            return (await self._repository._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                next_status,
            )).graph

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._repository._projection_readback(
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
        if tenant_id != self._repository._tenant_id:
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
            before = await self._repository._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._repository._graph_key(graph_id))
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
            return (await self._repository._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )).graph

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._repository._projection_readback(
                graph_id,
                tenant_id=tenant_id,
            )
            if converged:
                current = next(
                    (
                        value
                        for value in await self._repository.list_nodes(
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
        if tenant_id != self._repository._tenant_id:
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
            before = await self._repository._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._repository._graph_key(graph_id))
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
            return (await self._repository._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                _isolated_graph_status(next_nodes, before.graph.nodes),
            )).graph

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            state = await self._repository.graph_state(graph_id, tenant_id=tenant_id)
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
        if tenant_id != self._repository._tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        async def mutate(transaction: StateTransaction) -> TaskGraphView:
            before = await self._repository._event_state_in_transaction(transaction, graph_id)
            if before is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            graph_record = await transaction.get_record(self._repository._graph_key(graph_id))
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
            return (await self._repository._apply_graph_transition(
                transaction,
                before,
                graph_record,
                next_nodes,
                next_status,
            )).graph

        try:
            return await self._repository._mutate_with_event_retry(mutate)
        except AIError as error:
            if error.code not in _COMMIT_READBACK_CODES:
                raise
            view, converged = await self._repository._projection_readback(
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

    async def register_cancel_request(
        self,
        operation: OperationLedgerInput,
    ) -> tuple[OperationLedgerRecord, bool]:
        if operation.tenant_id != self._repository._tenant_id:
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
            graph_key = self._repository._graph_key(operation.resource_id)
            graph_record = await transaction.get_record(graph_key)
            if graph_record is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            self._repository._validate_graph_record(graph_record, operation.resource_id)
            if (
                await transaction.guard_record(
                    graph_key,
                    expected_storage_revision=graph_record.storage_revision,
                )
                is None
            ):
                raise _TaskEventAppendConflict()
            return await _append_operation(transaction, self._repository, operation)

        return await self._repository._mutate_with_event_retry(mutate)
