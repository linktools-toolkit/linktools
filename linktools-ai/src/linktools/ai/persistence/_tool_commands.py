#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable tool-effect state commands."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from linktools.core import environ

from ..core import (
    ApprovalStatus,
    ExecutionStatus,
    ExternalCallStatus,
    ToolOperationStatus,
    canonical_sha256,
)
from ..errors import AIError, ErrorCode
from ..storage import StoredPayload
from ._native_tool_error import NativeToolErrorReference
from ..execution import ExecutionControlRecord
from .contracts import (
    deferred_resource_id,
    BudgetRepository,
    ApprovalRecord,
    ExecutionRecord,
    ExecutionRepository,
    ExternalCallRecord,
    CheckpointRepositories,
    ToolOperationAdmission,
    ToolBoundaryReceipt,
    ToolOperationRecord,
    decode_tool_operation_failure,
)
from .durability import (
    CommitObservation,
    DurableCommitState,
    run_durable_commit,
)
from .turns import SourceTurnWriteFence
from ._checkpoint_repositories import (
    ToolRepositoryImpl,
    tool_admission_matches as _tool_admission_matches,
)
from .state import Observed, StateGroupTransaction, StateStore, StateTransaction
from ._repository_common import (
    dedupe_stores as _dedupe_stores,
    partial_runtime_commit as _partial_integrity,
    read_execution,
    same_group as _same_group,
)


if TYPE_CHECKING:
    from ..core import JsonValue

_logger = environ.get_logger("ai.runtime.state.commands")


class ToolStateCommands:
    """Own durable admission, result settlement and takeover of tool operations."""

    def __init__(
        self,
        execution: ExecutionRepository,
        *,
        checkpoint: CheckpointRepositories | None,
        tools: object | None,
        budgets: BudgetRepository | None,
        background_tasks: "set[asyncio.Task[object]]",
        observe_cancellation: bool,
    ) -> None:
        self._execution = execution
        self._tenant_id = execution.tenant_id
        self._checkpoint = checkpoint
        self._tools = tools
        self._budgets = budgets
        self._background_tasks = background_tasks
        self._observe_cancellation = observe_cancellation

    async def commit_tool_terminal(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
        observed: Observed[ToolOperationRecord] | None = None,
        result_payload: StoredPayload | None = None,
        error_code: str | None = None,
        error_payload: StoredPayload | None = None,
    ) -> tuple[Observed[ToolOperationRecord], bool]:
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if result_payload is not None:
            if error_code is not None or error_payload is not None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "successful_tool_terminal_includes_error_fields"},
                )
        elif error_code is None or error_payload is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "failed_tool_terminal_missing_error_code_or_payload"},
            )
        else:
            decode_tool_operation_failure(error_code, error_payload)
        expected_status = (
            ToolOperationStatus.COMPLETED
            if result_payload is not None
            else ToolOperationStatus.FAILED
        )
        terminal_error_code: str | None = None
        terminal_error_payload: StoredPayload | None = None
        if result_payload is None:
            terminal_error_code = cast(str, error_code)
            terminal_error_payload = cast(StoredPayload, error_payload)
        stores = [tools.state_store]
        if self._observe_cancellation:
            stores.append(self._execution.state_store)
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        cancelled = False
        cancellation_requested = False

        async def callback(group: StateGroupTransaction) -> Observed[ToolOperationRecord]:
            nonlocal cancellation_requested
            transaction = group.transaction(tools.state_store)
            if result_payload is not None:
                record = await tools.complete_in_transaction(
                    transaction,
                    tool_operation_id,
                    tenant_id=tenant_id,
                    owner=owner,
                    fence=fence,
                    observed=observed,
                    result_payload=result_payload,
                )
            else:
                record = await tools.fail_in_transaction(
                    transaction,
                    tool_operation_id,
                    tenant_id=tenant_id,
                    owner=owner,
                    fence=fence,
                    observed=observed,
                    error_code=terminal_error_code,
                    error_payload=terminal_error_payload,
                )
            if self._observe_cancellation:
                execution = await self._execution.get_in_transaction(
                    group.transaction(self._execution.state_store), record.value.execution_id, tenant_id=tenant_id,
                )
                cancellation_requested = execution is None or execution.status in {
                    ExecutionStatus.CANCELLING, ExecutionStatus.CANCELLED,
                }
            return record

        async def readback() -> CommitObservation[Observed[ToolOperationRecord]]:
            nonlocal cancellation_requested
            receipt = await tools.observe_operation(
                tool_operation_id,
                tenant_id=tenant_id,
            )
            observed = None if receipt is None else receipt.value
            if observed is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if observed.status is expected_status:
                if observed.owner != owner or observed.fence != fence:
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                    )
                if result_payload is not None:
                    if observed.result_payload != result_payload:
                        return CommitObservation(
                            DurableCommitState.NOT_COMMITTED,
                            error=AIError(ErrorCode.TOOL_RESULT_CONFLICT),
                        )
                elif (
                    observed.error_code != terminal_error_code
                    or observed.error_payload != terminal_error_payload
                ):
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                    )
                if self._observe_cancellation:
                    execution = await read_execution(self._execution, observed.execution_id, tenant_id=tenant_id)
                    cancellation_requested = execution is None or execution.status in {
                        ExecutionStatus.CANCELLING, ExecutionStatus.CANCELLED,
                    }
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=receipt,
                )
            if (
                observed.status in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}
                and observed.owner == owner
                and observed.fence == fence
            ):
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if observed.status is ToolOperationStatus.EFFECT_UNKNOWN:
                return CommitObservation(
                    DurableCommitState.NOT_COMMITTED,
                    error=AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={"phase": "tool_terminal_readback", "reason": "receipt_marked_effect_unknown"},
                    ),
                )
            return CommitObservation(
                DurableCommitState.NOT_COMMITTED,
                error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
            )

        while True:
            result = await run_durable_commit(
                lambda: stores[0].storage_group.mutate(stores, callback),
                readback,
                background_tasks=self._background_tasks,
            )
            cancelled = cancelled or result.cancelled
            if result.state is DurableCommitState.COMMITTED:
                if result.value is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "confirmed_tool_terminal_receipt_missing"},
                    )
                if cancelled:
                    raise asyncio.CancelledError
                return result.value, cancellation_requested
            if result.state is DurableCommitState.NOT_COMMITTED:
                if (
                    isinstance(result.error, AIError)
                    and result.error.code is ErrorCode.STORAGE_CONFLICT
                ):
                    observed = None
                    await asyncio.sleep(0)
                    continue
                if result.error is not None:
                    raise result.error
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_commit", "reason": "tool_terminal_commit_partially_visible"},
                ) from result.error
            if isinstance(result.error, AIError) and result.error.code in {
                ErrorCode.TOOL_OPERATION_CONFLICT,
                ErrorCode.TOOL_RESULT_CONFLICT,
                ErrorCode.TOOL_EFFECT_UNKNOWN,
            }:
                raise result.error
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_terminal_commit"}) from result.error

    async def commit_tool_deferred(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
    ) -> ToolOperationRecord:
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        stores = [tools.state_store]

        async def callback(group: StateGroupTransaction) -> ToolOperationRecord:
            return await tools.defer_in_transaction(
                group.transaction(tools.state_store),
                tool_operation_id,
                tenant_id=tenant_id,
                owner=owner,
                fence=fence,
            )

        async def readback() -> CommitObservation[ToolOperationRecord]:
            observed = await tools.get_operation(
                tool_operation_id,
                tenant_id=tenant_id,
            )
            if observed is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if (
                observed.status is ToolOperationStatus.PENDING
                and observed.owner is None
                and observed.fence == fence
            ):
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=observed,
                )
            if (
                observed.status is ToolOperationStatus.CLAIMED
                and observed.owner == owner
                and observed.fence == fence
            ):
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            return CommitObservation(
                DurableCommitState.NOT_COMMITTED,
                error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
            )

        result = await run_durable_commit(
            lambda: stores[0].storage_group.mutate(stores, callback),
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED and result.value is not None:
            if result.cancelled:
                raise asyncio.CancelledError
            return result.value
        if result.error is not None:
            raise result.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_deferred_commit"})

    async def commit_external_tool_result(
        self, expected: ToolOperationRecord, supplied: ExternalCallRecord, *,
        source_agent_run_id: str,
        result_payload: StoredPayload | None = None, error_code: str | None = None,
        error_payload: StoredPayload | None = None,
    ) -> ToolOperationRecord:
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        external = self._checkpoint.external_calls
        stores = [tools.state_store, external.state_store]
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if (supplied.execution_id != expected.execution_id or supplied.call_id != deferred_resource_id(
                "external-call-v1", self._tenant_id, expected.execution_id,
                source_agent_run_id, expected.tool_call_id)):
            raise AIError(ErrorCode.EXTERNAL_RESULT_CONFLICT)
        async def mutate(group: StateGroupTransaction) -> ToolOperationRecord:
            source = await external.get_in_transaction(
                group.transaction(external.state_store), supplied.call_id, tenant_id=self._tenant_id,
            )
            if source != supplied or source.status is not ExternalCallStatus.SUPPLIED:
                raise AIError(ErrorCode.EXTERNAL_RESULT_CONFLICT)
            return await tools.settle_deferred_result_in_transaction(
                group.transaction(tools.state_store), expected, result_payload=result_payload,
                error_code=error_code, error_payload=error_payload,
            )
        while True:
            try:
                return await stores[0].storage_group.mutate(stores, mutate)
            except AIError as error:
                if error.code not in {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}:
                    raise
                # Repeating this exact supplied result is an idempotent source-checked CAS.
                await asyncio.sleep(0)

    async def commit_denied_tool_result(
        self, expected: ToolOperationRecord, decision: ApprovalRecord, *,
        source_agent_run_id: str, error_payload: StoredPayload,
    ) -> ToolOperationRecord:
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        approvals = self._checkpoint.approvals
        stores = [tools.state_store, approvals.state_store]
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if (decision.execution_id != expected.execution_id or decision.approval_id != deferred_resource_id(
                "approval-v1", self._tenant_id, expected.execution_id,
                source_agent_run_id, expected.tool_call_id)):
            raise AIError(ErrorCode.APPROVAL_CONFLICT)
        async def mutate(group: StateGroupTransaction) -> ToolOperationRecord:
            source = await approvals.get_in_transaction(
                group.transaction(approvals.state_store), decision.approval_id, tenant_id=self._tenant_id,
            )
            if source != decision or source.status not in {ApprovalStatus.DENIED, ApprovalStatus.CANCELLED}:
                raise AIError(ErrorCode.APPROVAL_CONFLICT)
            return await tools.settle_deferred_result_in_transaction(
                group.transaction(tools.state_store), expected, result_payload=None,
                error_code=ErrorCode.TOOL_EXECUTION_FAILED.value, error_payload=error_payload,
            )
        while True:
            try:
                return await stores[0].storage_group.mutate(stores, mutate)
            except AIError as error:
                if error.code not in {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}:
                    raise
                await asyncio.sleep(0)

    async def reconcile_tool_turn_takeover(
        self, tool_operation_id: str, *, execution_id: str,
        producer_generation: int, producer_claim_id: str,
    ) -> ToolOperationRecord:
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        stores = [self._execution.state_store, tools.state_store]
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        async def mutate(group: StateGroupTransaction) -> ToolOperationRecord:
            execution, _ = await self._execution.require_execution_producer_in_transaction(
                group.transaction(self._execution.state_store), execution_id,
                expected_producer_generation=producer_generation, allow_cancelling=False,
            )
            if execution.producer_claim_id != producer_claim_id:
                raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False)
            return await tools.reconcile_turn_claim_in_transaction(
                group.transaction(tools.state_store), tool_operation_id,
                execution_id=execution_id, producer_generation=producer_generation,
                producer_claim_id=producer_claim_id, turn_stopping=False,
            )
        while True:
            try:
                return await stores[0].storage_group.mutate(stores, mutate)
            except AIError as error:
                if error.code not in {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}:
                    raise
                execution = await read_execution(self._execution, execution_id, tenant_id=self._tenant_id)
                if (execution is None or execution.status is not ExecutionStatus.STARTED
                        or execution.producer_generation != producer_generation
                        or execution.producer_claim_id != producer_claim_id):
                    raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False) from error
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    observed = await tools.get_operation(tool_operation_id, tenant_id=self._tenant_id)
                    if observed is not None and observed.status is not ToolOperationStatus.CLAIMED:
                        return observed
                await asyncio.sleep(0)

    async def reconcile_tool_turn_cancellation(
        self, tool_operation_id: str, *, execution_id: str,
        producer_generation: int, producer_claim_id: str,
    ) -> ToolOperationRecord:
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        stores = [self._execution.state_store, tools.state_store]
        if not _same_group(stores):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        async def mutate(group: StateGroupTransaction) -> ToolOperationRecord:
            execution, _ = await self._execution.require_execution_producer_in_transaction(
                group.transaction(self._execution.state_store), execution_id,
                expected_producer_generation=producer_generation, allow_cancelling=True,
            )
            if (execution.status is not ExecutionStatus.CANCELLING
                    or execution.producer_claim_id != producer_claim_id):
                raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False)
            return await tools.reconcile_turn_claim_in_transaction(
                group.transaction(tools.state_store), tool_operation_id,
                execution_id=execution_id, producer_generation=producer_generation,
                producer_claim_id=producer_claim_id, turn_stopping=True,
            )
        while True:
            try:
                return await stores[0].storage_group.mutate(stores, mutate)
            except AIError as error:
                if error.code not in {ErrorCode.STORAGE_CONFLICT, ErrorCode.STORAGE_COMMIT_UNKNOWN}:
                    raise
                execution = await read_execution(self._execution, execution_id, tenant_id=self._tenant_id)
                if (execution is None or execution.status is not ExecutionStatus.CANCELLING
                        or execution.producer_generation != producer_generation
                        or execution.producer_claim_id != producer_claim_id):
                    raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False) from error
                if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    observed = await tools.get_operation(tool_operation_id, tenant_id=self._tenant_id)
                    if observed is not None and observed.status is not ToolOperationStatus.CLAIMED:
                        return observed
                await asyncio.sleep(0)

    def _tool_budget_repository(self, execution: ExecutionControlRecord | ExecutionRecord) -> BudgetRepository | None:
        if execution.budget_scope_id is None:
            return None
        if self._budgets is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                          safe_details={"reason": "run_budget_owner_missing"})
        return self._budgets

    def _tool_budget_call_id(self, operation: ToolOperationRecord) -> str:
        return canonical_sha256({
            "execution_id": operation.execution_id,
            "tool_operation_id": operation.tool_operation_id,
            "fence": operation.fence,
        })

    async def commit_tool_admission_boundary(
        self, request: ToolOperationAdmission, *, execution: Observed[ExecutionRecord],
        observed: Observed[ToolOperationRecord] | None = None,
        next_execution: ExecutionRecord | None = None,
        known_new: bool = False,
        write: Callable[[StateGroupTransaction], Awaitable[None]] | None = None,
        readback_write: Callable[[], Awaitable[bool]] | None = None,
        stores: Sequence[StateStore] = (),
        turn_fence: SourceTurnWriteFence | None = None,
        _graph_approval: bool = False,
    ) -> ToolBoundaryReceipt:
        """Fence final leaf admission and publish its prepared native event once."""
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        current = execution.value
        if (request.execution_id != current.execution_id
                or request.producer_generation != current.producer_generation
                or request.owner != current.producer_claim_id):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        graph_approvals = None
        if _graph_approval:
            if self._checkpoint is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            continuation = None if current.recovery is None else current.recovery.pending_tools
            approved = () if continuation is None else tuple(
                item for item in continuation.approvals if item.tool_call_id == request.tool_call_id
            )
            if (type(tools) is not ToolRepositoryImpl or len(approved) != 1 or known_new or observed is not None
                    or not current.requires_task_invocation_capture or current.session_id is not None
                    or current.root_execution_id != current.execution_id or write is None or not stores
                    or current.recovery is None or current.recovery.agent_run_id != request.agent_run_id
                    or current.recovery.source_agent_run_id != continuation.source_agent_run_id
                    or request.recovery_agent_run_id != continuation.source_agent_run_id
                    or request.tool_operation_id != approved[0].operation_id
                    or request.tool_name != approved[0].tool_name
                    or request.arguments_digest != approved[0].arguments_payload.digest):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            graph_approvals = self._checkpoint.approvals
            graph_approval_id = deferred_resource_id(
                "approval-v1", self._tenant_id, current.execution_id, continuation.source_agent_run_id, request.tool_call_id,
            )

        target = current if next_execution is None else next_execution
        budget = self._tool_budget_repository(current)
        participants = _dedupe_stores((self._execution.state_store, tools.state_store,
                                      *((budget.state_store,) if budget is not None else ()),
                                      *((turn_fence.store,) if turn_fence is not None else ()),
                                      *((graph_approvals.state_store,) if graph_approvals is not None else ()), *stores))
        if not _same_group(participants):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

        control_conflict = False
        retry_execution: Observed[ExecutionRecord] | None = None
        cancelled = False
        admission_id = uuid4().hex
        budget_call_id: str | None = None

        async def operation() -> ToolBoundaryReceipt:
            async def mutate(group: StateGroupTransaction) -> ToolBoundaryReceipt:
                nonlocal control_conflict, budget_call_id
                try:
                    control = await self._execution.commit_boundary_in_transaction(
                        group.transaction(self._execution.state_store), execution,
                        next_record=target, expected_producer_generation=current.producer_generation,
                        expected_producer_claim_id=request.owner,
                        **({} if turn_fence is None else {"turn_fence": turn_fence}),
                    )
                except AIError as error:
                    control_conflict = error.code is ErrorCode.STORAGE_CONFLICT
                    raise
                tool_tx = group.transaction(tools.state_store)
                expected_pending = None
                if graph_approvals is not None:
                    source = await graph_approvals.get_in_transaction(
                        group.transaction(graph_approvals.state_store), graph_approval_id, tenant_id=self._tenant_id,
                    )
                    expected_pending = await tools.get_operation_in_transaction(
                        tool_tx, request.tool_operation_id, tenant_id=self._tenant_id,
                    )
                    if (source is None or source.execution_id != request.execution_id
                            or source.approval_id != graph_approval_id or source.status is not ApprovalStatus.APPROVED
                            or expected_pending is None or expected_pending.status is not ToolOperationStatus.PENDING
                            or expected_pending.owner is not None
                            or expected_pending.agent_run_id != request.recovery_agent_run_id):
                        raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)
                effect = await tools.admit_in_transaction(
                    tool_tx, request, observed=observed, known_new=known_new, expected_pending=expected_pending,
                )
                usage = None
                if budget is not None and effect.value.status is ToolOperationStatus.CLAIMED:
                    budget_call_id = self._tool_budget_call_id(effect.value)
                    usage = await budget.admit_tool_in_transaction(
                        group.transaction(budget.state_store), current.budget_scope_id, budget_call_id,
                        admission_id=admission_id,
                    )
                if write is not None:
                    await write(group)
                return ToolBoundaryReceipt(control, effect, usage)
            async def commit() -> ToolBoundaryReceipt:
                return await participants[0].storage_group.mutate(participants, mutate)
            return await commit() if budget is None else await budget.retry_admission(commit)

        async def readback() -> CommitObservation[ToolBoundaryReceipt]:
            nonlocal retry_execution
            if _graph_approval:
                # Without a confirmed same-group approval+effect receipt the
                # original side effect cannot be run or reclaimed speculatively.
                return CommitObservation(DurableCommitState.UNRESOLVED)
            control = await self._execution.get_observed(current.execution_id, tenant_id=self._tenant_id)
            if control is None:
                return _partial_integrity()
            if control_conflict:
                if (control.value == current and control.value.status is ExecutionStatus.STARTED
                        and control.storage_revision > execution.storage_revision):
                    retry_execution = control
                return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                         error=AIError(ErrorCode.STORAGE_CONFLICT))
            effect = await tools.observe_operation(request.tool_operation_id, tenant_id=self._tenant_id)
            if effect is not None and not _tool_admission_matches(effect.value, request):
                return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                         error=AIError(ErrorCode.IDEMPOTENCY_CONFLICT))
            if (control.value == target and control.storage_revision >= execution.storage_revision + 1
                    and effect is not None):
                usage = None
                if (budget is not None and effect.value.status is ToolOperationStatus.CLAIMED
                        and budget_call_id is None):
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if budget is not None and budget_call_id is not None:
                    if self._tool_budget_call_id(effect.value) != budget_call_id:
                        return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                                 error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT))
                    usage = await budget.read_tool_admission(
                        current.budget_scope_id, budget_call_id, admission_id=admission_id,
                    )
                    if usage is None:
                        return CommitObservation(DurableCommitState.NOT_COMMITTED)
                if write is not None and (readback_write is None or not await readback_write()):
                    return CommitObservation(DurableCommitState.UNRESOLVED,
                                             error=AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_boundary_readback"}))
                return CommitObservation(DurableCommitState.COMMITTED, value=ToolBoundaryReceipt(control, effect, usage))
            if control.value == current and control.storage_revision == execution.storage_revision:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                     error=AIError(ErrorCode.STORAGE_CONFLICT))

        while True:
            control_conflict = False
            retry_execution = None
            result = await run_durable_commit(operation, readback, background_tasks=self._background_tasks)
            cancelled = cancelled or result.cancelled
            if result.state is DurableCommitState.COMMITTED and result.value is not None:
                if cancelled:
                    raise asyncio.CancelledError
                return result.value
            if (result.state is DurableCommitState.NOT_COMMITTED and retry_execution is not None
                    and isinstance(result.error, AIError) and result.error.code is ErrorCode.STORAGE_CONFLICT):
                if cancelled:
                    raise asyncio.CancelledError
                execution = retry_execution
                continue
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_admission_commit"})

    def can_record_tool_results(self) -> bool:
        """Recording and the tool receipt need one shared mutation group."""
        return self._tools is not None and _same_group(
            (self._tools.state_store, self._execution.state_store),
        )

    async def commit_tool_terminal_boundary(
        self, tool_operation_id: str, *, tenant_id: str, owner: str, fence: int,
        execution: Observed[ExecutionRecord], observed: Observed[ToolOperationRecord] | None = None,
        result_payload: StoredPayload | None = None, error_code: str | None = None,
        error_payload: StoredPayload | None = None,
        error_source: NativeToolErrorReference | None = None,
        write: Callable[[StateGroupTransaction], Awaitable[None]] | None = None,
        readback_write: Callable[[], Awaitable[bool]] | None = None,
        stores: Sequence[StateStore] = (),
        after_complete: Callable[[StateTransaction], Awaitable[None]] | None = None,
        record_update: "Callable[[Mapping[str, JsonValue] | None], Mapping[str, JsonValue]] | None" = None,
    ) -> ToolBoundaryReceipt:
        """Settle a permitted certain effect independently of the live producer."""
        tools = self._tools
        if tools is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if (result_payload is None) == (error_code is None or error_payload is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "tool_terminal_requires_one_complete_result_or_error"},
            )
        if result_payload is not None and (error_code is not None or error_payload is not None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "tool_terminal_result_contains_error_fields"},
            )
        if error_source is not None and (result_payload is not None or write is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "tool_error_source_requires_failed_commit_with_writer"},
            )
        if result_payload is None:
            decode_tool_operation_failure(error_code, error_payload)
        if observed is not None and observed.value.execution_id != execution.value.execution_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_commit", "reason": "observed_tool_receipt_owned_by_different_execution"},
            )
        recording_stores = () if record_update is None else (self._execution.state_store,)
        participants = _dedupe_stores((tools.state_store, *stores, *recording_stores))
        if not _same_group(participants):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        write_error: BaseException | None = None
        retry_observed: Observed[ToolOperationRecord] | None = None
        cancelled = False

        async def settle(
            transaction: StateTransaction, completion: Callable[[StateTransaction, datetime], Awaitable[None]] | None,
        ) -> Observed[ToolOperationRecord]:
            if result_payload is not None:
                return await tools.complete_in_transaction(
                    transaction, tool_operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                    observed=observed, result_payload=result_payload,
                    **({} if completion is None else {"after_complete": completion}),
                )
            return await tools.fail_in_transaction(
                transaction, tool_operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                observed=observed, error_code=error_code, error_payload=error_payload, error_source=error_source,
            )

        async def operation() -> ToolBoundaryReceipt:
            async def mutate(group: StateGroupTransaction) -> ToolBoundaryReceipt:
                nonlocal write_error
                if write is not None and error_source is not None:
                    try:
                        await write(group)
                    except BaseException as error:
                        write_error = error
                        raise
                recorded = None

                async def complete_recording(transaction: StateTransaction, completed_at: datetime) -> None:
                    nonlocal recorded
                    if record_update is not None:
                        recorded = await self._execution.update_recorded_data_in_transaction(
                            group.transaction(self._execution.state_store), execution.value.execution_id,
                            tenant_id=tenant_id, producer_generation=execution.value.producer_generation,
                            update=record_update, observed=execution, updated_at=completed_at,
                        )
                    if after_complete is not None:
                        await after_complete(transaction)

                effect = await settle(
                    group.transaction(tools.state_store),
                    complete_recording if record_update is not None or after_complete is not None else None,
                )
                if effect.value.execution_id != execution.value.execution_id:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "updated_tool_receipt_owned_by_different_execution"},
                    )
                if write is not None and error_source is None:
                    try:
                        await write(group)
                    except BaseException as error:
                        write_error = error
                        raise
                return ToolBoundaryReceipt(execution if recorded is None else recorded, effect)
            return await participants[0].storage_group.mutate(participants, mutate)

        async def readback() -> CommitObservation[ToolBoundaryReceipt]:
            nonlocal retry_observed
            effect = await tools.observe_operation(tool_operation_id, tenant_id=tenant_id)
            if effect is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            value = effect.value
            if value.owner != owner or value.fence != fence or value.execution_id != execution.value.execution_id:
                return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                         error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT))
            expected_status = ToolOperationStatus.COMPLETED if result_payload is not None else ToolOperationStatus.FAILED
            if value.status is expected_status:
                if (value.result_payload != result_payload or value.error_code != error_code
                        or value.error_payload != error_payload):
                    return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                             error=AIError(ErrorCode.TOOL_RESULT_CONFLICT))
                if write is not None and (readback_write is None or not await readback_write()):
                    return CommitObservation(DurableCommitState.UNRESOLVED,
                                             error=AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_boundary_readback"}))
                confirmed_execution = execution
                if record_update is not None:
                    confirmed_execution = await self._execution.get_observed(
                        execution.value.execution_id, tenant_id=tenant_id,
                    )
                    if confirmed_execution is None:
                        return CommitObservation(DurableCommitState.UNRESOLVED)
                return CommitObservation(DurableCommitState.COMMITTED, value=ToolBoundaryReceipt(confirmed_execution, effect))
            if value.status in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}:
                retry_observed = effect
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            return CommitObservation(DurableCommitState.NOT_COMMITTED,
                                     error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT))

        while True:
            result = await run_durable_commit(operation, readback, background_tasks=self._background_tasks)
            cancelled = cancelled or result.cancelled
            if result.state is DurableCommitState.COMMITTED and result.value is not None:
                if cancelled:
                    raise asyncio.CancelledError
                return result.value
            if write_error is not None:
                # Failure to publish an SDK event cannot erase a permitted external outcome.
                # This is a new short transaction after the failed group has rolled back.
                if record_update is None:
                    await self.commit_tool_terminal(
                        tool_operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                        observed=None, result_payload=result_payload, error_code=error_code, error_payload=error_payload,
                    )
                else:
                    await self.commit_tool_terminal_boundary(
                        tool_operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                        execution=execution, result_payload=result_payload, record_update=record_update,
                    )
                raise write_error
            if (result.state is DurableCommitState.NOT_COMMITTED
                    and isinstance(result.error, AIError) and result.error.code is ErrorCode.STORAGE_CONFLICT
                    and retry_observed is not None):
                observed = retry_observed
                retry_observed = None
                continue
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_terminal_boundary_commit"})

    async def commit_tool_admission(
        self,
        request: ToolOperationAdmission,
        *, observed: Observed[ToolOperationRecord] | None = None,
    ) -> Observed[ToolOperationRecord]:
        admission_id = uuid4().hex
        budget_scope_id: str | None = None
        budget_call_id: str | None = None

        async def attempt() -> Observed[ToolOperationRecord]:
            if self._tools is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            _logger.debug(
                "tool admission checkpoint requested: operation=%s",
                request.tool_operation_id,
            )
            stores = [self._tools.state_store]
            if request.producer_generation is not None:
                stores.append(self._execution.state_store)
                if self._budgets is not None:
                    stores.append(self._budgets.state_store)
                if not _same_group(stores):
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)

            async def callback(group: StateGroupTransaction) -> Observed[ToolOperationRecord]:
                nonlocal budget_scope_id, budget_call_id
                execution = None
                if request.producer_generation is not None:
                    execution_transaction = group.transaction(self._execution.state_store)
                    execution, _ = await self._execution.require_execution_producer_in_transaction(
                        execution_transaction,
                        request.execution_id,
                        expected_producer_generation=request.producer_generation,
                        allow_cancelling=False,
                    )
                    if execution.producer_claim_id != request.owner:
                        raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False)
                operation = await self._tools.admit_in_transaction(
                    group.transaction(self._tools.state_store),
                    request, observed=observed,
                )
                budget = None if execution is None else self._tool_budget_repository(execution)
                if budget is not None and operation.value.status is ToolOperationStatus.CLAIMED:
                    budget_scope_id = execution.budget_scope_id
                    budget_call_id = self._tool_budget_call_id(operation.value)
                    await budget.admit_tool_in_transaction(
                        group.transaction(budget.state_store), budget_scope_id, budget_call_id,
                        admission_id=admission_id,
                    )
                return operation

            async def commit() -> Observed[ToolOperationRecord]:
                return await stores[0].storage_group.mutate(stores, callback)

            try:
                return await commit() if self._budgets is None else await self._budgets.retry_admission(commit)
            except AIError as error:
                if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                    raise
                receipt = await self._tools.observe_operation(
                    request.tool_operation_id,
                    tenant_id=self._tools.tenant_id,
                )
                source = None if receipt is None else receipt.value
                if source is None:
                    return await stores[0].storage_group.mutate(stores, callback)
                if not _tool_admission_matches(source, request):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "runtime_commit", "reason": "published_tool_admission_differs_from_request"},
                    ) from error
                if budget_call_id is not None:
                    if self._tool_budget_call_id(source) != budget_call_id:
                        raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT) from error
                    usage = await self._budgets.read_tool_admission(
                        budget_scope_id, budget_call_id, admission_id=admission_id,
                    )
                    if usage is None:
                        return await commit()
                if source.status is ToolOperationStatus.EFFECT_UNKNOWN:
                    raise AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={"phase": "tool_claim", "reason": "receipt_marked_effect_unknown"},
                    ) from error
                if source.status is ToolOperationStatus.CANCELLED:
                    raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT) from error
                if source.status in {
                    ToolOperationStatus.CLAIMED,
                    ToolOperationStatus.COMPLETED,
                    ToolOperationStatus.FAILED,
                }:
                    return receipt
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error

        while True:
            try:
                result = await attempt()
                if result.value.status is ToolOperationStatus.EFFECT_UNKNOWN:
                    raise AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={"phase": "tool_claim_readback", "reason": "receipt_marked_effect_unknown"},
                    )
                return result
            except AIError as error:
                if error.code is not ErrorCode.STORAGE_CONFLICT:
                    raise
                if request.producer_generation is not None:
                    execution = await read_execution(self._execution, request.execution_id, tenant_id=self._tenant_id)
                    if (
                        execution is None
                        or execution.producer_generation != request.producer_generation
                        or execution.producer_claim_id != request.owner
                        or execution.status is not ExecutionStatus.STARTED
                    ):
                        raise AIError(ErrorCode.STORAGE_CONFLICT, retryable=False) from error
                tools = self._tools
                if tools is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY) from error
                receipt = await tools.observe_operation(
                    request.tool_operation_id,
                    tenant_id=tools.tenant_id,
                )
                source = None if receipt is None else receipt.value
                if source is None:
                    await asyncio.sleep(0)
                    continue
                if not _tool_admission_matches(source, request):
                    raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT) from error
                if source.status is ToolOperationStatus.EFFECT_UNKNOWN:
                    raise AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={"phase": "tool_claim", "reason": "receipt_marked_effect_unknown"},
                    ) from error
                if source.status is ToolOperationStatus.CANCELLED:
                    raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT) from error
                if source.status in {
                    ToolOperationStatus.COMPLETED,
                    ToolOperationStatus.FAILED,
                }:
                    return receipt
                observed = None
                await asyncio.sleep(0)


__all__ = ["ToolStateCommands"]
