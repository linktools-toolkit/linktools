#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable local execution recovery coordination."""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Protocol, TypeVar

from linktools.core import environ
from pydantic_ai.messages import ModelMessage, ToolCallPart
from pydantic_ai.tools import (
    DeferredToolRequests,
    DeferredToolResults,
    ToolApproved,
    ToolDenied,
)

from ..agent import AgentBinding, AgentBindingContract
from ..capability import PydanticToolControlCapability
from ..core import (
    deterministic_id,
    ApprovalStatus,
    ExecutionStatus,
    ExternalCallStatus,
    IdempotencyStatus,
    JsonValue,
    OperationKind,
    OperationLedgerInput,
    OperationLedgerRecord,
    OperationStatus,
    Page,
    Principal,
    ResourceKind,
    StopReason,
    ToolOperationStatus,
    UsageMetrics,
    canonical_sha256,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..storage import StoredPayload
from ..spec import CapabilityRef, RepositoryInstructionResolver, RepositoryInstructions
from ..inputs import CanonicalUserInput
from ._repository_instructions import (
    _discover_repository_overlay,
    _instruction_paths,
    _repository_instructions_contain,
    _validate_repository_instruction_overlay,
)
from ._tool import RecordUpdate
from ..execution import (
    ExecutionRecoveryEffect,
    ResolveToolEffectRequest,
    ToolEffectApplied,
    ToolEffectFailed,
    ToolEffectNotApplied,
    ToolEffectResolutionResult,
)
from ..execution import ExecutionRequest
from ..persistence.contracts import (
    deferred_resource_id,
    ApprovalRecord,
    ExternalCallRecord,
    PendingDeferredCall,
    PendingToolContinuation,
    RecoveryHandoffPhase,
    ToolOperationRecord,
)
from ..session import ConversationCursor
from ..execution import ExecutionRecord, ExecutionRecoveryState, IdempotencyRecord, RuntimePayloadRef
from ..persistence.runs import AgentRunCheckpoint, AgentRunRecord

if TYPE_CHECKING:
    from ._turn_lifecycle import _RuntimeTurnLifecycle
    from ._terminal_handoff import _TerminalHandoffCoordinator

_logger = environ.get_logger("ai.runtime.local")
_T = TypeVar("_T")


def _is_standalone_prepared_terminal(execution: ExecutionRecord) -> bool:
    recovery = execution.recovery
    return (
        execution.status is ExecutionStatus.STARTED
        and execution.session_id is None
        and execution.conversation
        and execution.parent_execution_id is None
        and not execution.requires_task_invocation_capture
        and recovery is not None
        and recovery.handoff_phase is RecoveryHandoffPhase.PREPARED
        and recovery.terminal_handoff is not None
        and recovery.terminal_handoff.conversation is None
        and recovery.terminal_handoff.outcome.terminal_status is ExecutionStatus.SUCCEEDED
    )


@dataclass(frozen=True, slots=True)
class _DeferredResume:
    execution: ExecutionRecord
    history: tuple[ModelMessage, ...]
    results: DeferredToolResults
    producer_generation: int
    binding: AgentBinding = field(repr=False, compare=False)
    output_retries_used: int


class _RecoveryCoordinatorPort(Protocol):
    """Durable and orchestration operations consumed by recovery coordination."""

    @property
    def tenant_id(self) -> str: ...

    turn_lifecycle: "_RuntimeTurnLifecycle"

    async def _list_recoverable_executions(
        self,
        *,
        cursor: str | None,
    ) -> Page[ExecutionRecord]: ...

    async def _recovery_failure_effects(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> tuple[ExecutionRecoveryEffect, ...]: ...

    async def _reconcile_cancelled_tool_claims(self, execution: ExecutionRecord) -> None: ...

    async def _reconcile_tool_effects(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> tuple[tuple[ExecutionRecoveryEffect, ...], int]: ...

    def _defer_recovery_reconcile(self, execution_id: str) -> None: ...

    async def _get_tool_operation(
        self,
        operation_id: str,
        *,
        tenant_id: str,
    ) -> ToolOperationRecord | None: ...

    async def _tool_result_payload(
        self,
        execution: ExecutionRecord,
        operation_id: str,
        result: object,
        *,
        timestamp: datetime,
    ) -> StoredPayload: ...

    async def _tool_resolution_error_payload(
        self,
        execution: ExecutionRecord,
    ) -> StoredPayload: ...

    async def _resolve_tool_effect_command(
        self,
        execution_id: str,
        ledger: OperationLedgerInput,
        *,
        expected_fence: int,
        target_status: ToolOperationStatus,
        result_payload: StoredPayload | None,
        error_code: str | None,
        error_payload: StoredPayload | None,
        record_update: RecordUpdate | None = None,
    ) -> ToolOperationRecord: ...

    async def _persist_cancel_intent(
        self,
        execution: ExecutionRecord,
        operation: OperationLedgerInput,
    ) -> OperationLedgerRecord: ...

    async def load_execution(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> ExecutionRecord | None: ...

    async def _load_admitted_recovery_execution(
        self,
        admitted: ExecutionRecord,
        *,
        producer_generation: int,
        recovery_operation: OperationLedgerInput | None,
    ) -> ExecutionRecord: ...

    async def load_recovery_execution(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> ExecutionRecord | None: ...

    async def _tool_operation_references(
        self, execution: ExecutionRecord, source_agent_run_id: str,
    ) -> dict[str, str]: ...

    async def materialize_deferred_call(
        self,
        execution: ExecutionRecord,
        source_agent_run_id: str,
        call: ToolCallPart,
        metadata: Mapping[str, object],
        *,
        capability_ref: CapabilityRef | None = None,
        operation_id: str | None,
    ) -> PendingDeferredCall: ...

    async def commit_deferred_frontier(
        self,
        execution: ExecutionRecord,
        continuation: PendingToolContinuation,
        approval_records: tuple[ApprovalRecord, ...],
        external_records: tuple[ExternalCallRecord, ...],
        occurred_at: datetime,
        *,
        producer_generation: int | None = None,
    ) -> ExecutionRecord: ...

    async def load_approval(
        self,
        approval_id: str,
        *,
        tenant_id: str,
    ) -> ApprovalRecord | None: ...

    async def load_external_call(
        self,
        call_id: str,
        *,
        tenant_id: str,
    ) -> ExternalCallRecord | None: ...

    async def settle_denied_tool_result(
        self, execution: ExecutionRecord, source_agent_run_id: str,
        tool_call_id: str, decision: ApprovalRecord,
    ) -> None: ...

    async def settle_external_tool_result(
        self, execution: ExecutionRecord, source_agent_run_id: str,
        tool_call_id: str, supplied: ExternalCallRecord, result: JsonValue,
    ) -> None: ...

    async def read_deferred_payload(self, payload: StoredPayload) -> JsonValue: ...

    async def load_interrupted_checkpoint(
        self,
        agent_run_id: str,
        *, execution: ExecutionRecord,
    ) -> AgentRunCheckpoint: ...

    async def claim_deferred_resume(
        self,
        execution: ExecutionRecord,
        *, recovery_operation: OperationLedgerInput | None = None,
    ) -> ExecutionRecord: ...

    async def validate_binding(self, execution: ExecutionRecord, *, binding: AgentBinding | None = None) -> AgentBinding: ...

    async def validate_recovery_inputs(self, execution: ExecutionRecord, *, binding: AgentBinding | None = None) -> AgentBinding: ...

    async def _commit_recovery_required(
        self,
        execution: ExecutionRecord,
        error: AIError,
        effects: tuple[ExecutionRecoveryEffect, ...],
        *,
        expected_revision: int | None = None,
        producer_generation: int | None = None,
    ) -> ExecutionRecord: ...

    async def _reconcile_session_recovery(
        self,
        execution: ExecutionRecord,
        *,
        recovery_operation: OperationLedgerInput | None = None,
    ) -> bool: ...

    terminal_handoff: "_TerminalHandoffCoordinator"

    async def _release_session_execution(
        self,
        execution: ExecutionRecord,
    ) -> None: ...

    async def _recovery_idempotency(
        self,
        execution: ExecutionRecord,
    ) -> IdempotencyRecord: ...

    async def _ensure_recovery_idempotency(
        self,
        execution: ExecutionRecord,
        *,
        expected_status: IdempotencyStatus,
    ) -> IdempotencyRecord: ...

    async def _restore_recovery_idempotency(
        self,
        execution: ExecutionRecord,
        identity: IdempotencyRecord,
        *,
        expected_status: IdempotencyStatus,
    ) -> IdempotencyRecord: ...

    async def _expected_session_cursor(
        self,
        execution: ExecutionRecord,
    ) -> ConversationCursor | None: ...

    async def _commit_terminal(
        self,
        execution: ExecutionRecord,
        status: ExecutionStatus,
        output: StoredPayload | None,
        error_code: str | None,
        stop_reason: StopReason,
        *,
        binding: AgentBinding | None = None,
        agent_run_id: str | None = None,
        usage: UsageMetrics | None = None,
        safe_error_details: Mapping[str, JsonValue] | None = None,
        error_diagnostics: ErrorDiagnostics | None = None,
        expected_cursor: ConversationCursor | None = None,
        conversation_agent_run: AgentRunRecord | None = None,
        conversation_checkpoint: AgentRunCheckpoint | None = None,
        producer_generation: int | None = None,
        expected_revision: int | None = None,
    ) -> ExecutionRecord: ...

    async def _commit_start_recovery_checkpoint(
        self,
        execution: ExecutionRecord,
        identity: IdempotencyRecord,
    ) -> ExecutionRecord: ...

    async def _pending_cancel_operations(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> tuple[OperationLedgerRecord, ...]: ...

    async def _complete_recovered_cancel(
        self,
        resumed: ExecutionRecord,
        operations: tuple[OperationLedgerRecord, ...],
        *,
        expected_revision: int | None = None,
        producer_generation: int | None = None,
    ) -> ExecutionRecord: ...

    async def _commit_recovery_resume(
        self,
        execution: ExecutionRecord,
        *,
        recovery_operation: OperationLedgerInput | None = None,
    ) -> ExecutionRecord: ...

    async def _admit_recovery_without_producer(
        self, execution: ExecutionRecord, operation: OperationLedgerInput,
    ) -> None: ...

    def _reset_local_producer(self, execution_id: str) -> None: ...

    def _publish_recovery_resumed(
        self,
        execution_id: str,
        event_seq: int,
    ) -> None: ...

    async def restore_user_input(
        self,
        execution: ExecutionRecord,
    ) -> CanonicalUserInput: ...

    async def load_repository_instructions(
        self,
        reference: RuntimePayloadRef | None,
    ) -> RepositoryInstructions | None: ...

    async def commit_repository_instruction_overlay(
        self,
        execution: ExecutionRecord,
        overlay: RepositoryInstructions,
        *,
        producer_generation: int | None = None,
    ) -> ExecutionRecord: ...

    def _prepare_recovery_relaunch(self, execution_id: str) -> bool: ...

    def execution_task_set(
        self,
        execution_id: str,
    ) -> set[asyncio.Task[object]]: ...

    async def launch(
        self,
        request: ExecutionRequest,
        execution: ExecutionRecord,
        *,
        resume: _DeferredResume | None = None,
        producer_generation: int | None = None,
        recovery_operation: OperationLedgerInput | None = None,
    ) -> None: ...


class _RecoveryCoordinator:
    """Own durable recovery decisions while the backend owns worker lifecycle."""

    def __init__(
        self,
        port: _RecoveryCoordinatorPort,
        instruction_resolver: RepositoryInstructionResolver | None,
    ) -> None:
        self._port = port
        self._instruction_resolver = instruction_resolver
        self._relaunch_guard: Callable[[ExecutionRecord], Awaitable[bool]] | None = None

    def bind_relaunch_guard(
        self, guard: Callable[[ExecutionRecord], Awaitable[bool]],
    ) -> None:
        self._relaunch_guard = guard

    async def check_repository_instructions(
        self,
        *,
        execution: ExecutionRecord,
        initial: RepositoryInstructions | None,
        overlay: RepositoryInstructions | None,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, object],
        path_fields: tuple[str, ...],
        producer_generation: int | None = None,
    ) -> RepositoryInstructions | None:
        paths = _instruction_paths(arguments, path_fields)
        resolver = self._instruction_resolver
        if not paths or resolver is None:
            return overlay
        current = await self._port.load_recovery_execution(
            execution.execution_id,
            tenant_id=self._port.tenant_id,
        )
        if (
            current is None
            or current.recovery is None
            or current.recovery_state is not ExecutionRecoveryState.ACTIVE
            or current.recovery.agent_run_id is None
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_commit", "reason": "active_recovery_owner_missing"},
            )
        persisted_overlay = await self._port.load_repository_instructions(
            current.recovery.repository_instruction_overlay
        )
        _validate_repository_instruction_overlay(current, persisted_overlay)
        next_overlay = await _discover_repository_overlay(resolver, initial, persisted_overlay, paths)
        if next_overlay is None:
            return persisted_overlay
        committed = await self._port.commit_repository_instruction_overlay(
            current, next_overlay, producer_generation=producer_generation,
        )
        if committed.recovery is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_commit", "reason": "committed_recovery_checkpoint_missing"},
            )
        committed_overlay = await self._port.load_repository_instructions(
            committed.recovery.repository_instruction_overlay
        )
        _validate_repository_instruction_overlay(committed, committed_overlay)
        if (
            committed_overlay is None
            or not _repository_instructions_contain(committed_overlay, next_overlay)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "repository_instruction_commit", "reason": "saved_instruction_overlay_mismatch"},
            )
        _logger.info(
            "repository instructions extended: execution=%s step=%s tool_call=%s",
            execution.execution_id,
            current.recovery.agent_run_id,
            tool_call_id,
        )
        return committed_overlay

    async def commit_deferred_pause(
        self,
        execution: ExecutionRecord,
        requests: DeferredToolRequests,
        *,
        agent_run_id: str,
        paused_at: datetime,
        producer_generation: int | None = None,
        capability_refs: Mapping[str, CapabilityRef] | None = None,
    ) -> ExecutionRecord:
        current = await self._port.load_recovery_execution(
            execution.execution_id, tenant_id=self._port.tenant_id,
        )
        if current is None or current.recovery is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_pause", "reason": "active_execution_or_recovery_missing"},
            )
        if current.status is ExecutionStatus.CANCELLING:
            raise asyncio.CancelledError
        if current.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            return current
        if (
            current.status is not ExecutionStatus.STARTED
            or current.recovery_state is not ExecutionRecoveryState.ACTIVE
            or current.recovery.agent_run_id != agent_run_id
        ):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        metadata = requests.metadata
        operation_ids = (await self._port._tool_operation_references(current, agent_run_id)
                         if requests.approvals or requests.calls else {})
        approvals_list: list[PendingDeferredCall] = []
        for call in requests.approvals:
            approvals_list.append(
                await self._port.materialize_deferred_call(
                    current,
                    agent_run_id,
                    call,
                    metadata.get(call.tool_call_id, {}),
                    operation_id=operation_ids.get(call.tool_call_id),
                    capability_ref=None if capability_refs is None else capability_refs.get(call.tool_call_id),
                )
            )
        approvals = tuple(approvals_list)
        calls_list: list[PendingDeferredCall] = []
        for call in requests.calls:
            calls_list.append(
                await self._port.materialize_deferred_call(
                    current,
                    agent_run_id,
                    call,
                    metadata.get(call.tool_call_id, {}),
                    operation_id=operation_ids.get(call.tool_call_id),
                    capability_ref=None if capability_refs is None else capability_refs.get(call.tool_call_id),
                )
            )
        calls = tuple(calls_list)
        continuation = PendingToolContinuation(
            source_agent_run_id=agent_run_id,
            approvals=approvals,
            calls=calls,
        )
        approval_records = tuple(
            ApprovalRecord(
                deferred_resource_id(
                    "approval-v1",
                    self._port.tenant_id,
                    current.execution_id,
                    agent_run_id,
                    item.tool_call_id,
                ),
                current.execution_id,
                ApprovalStatus.PENDING,
                None,
                None,
                None,
                None,
                paused_at,
                None,
            )
            for item in approvals
        )
        external_records = tuple(
            ExternalCallRecord(
                deferred_resource_id(
                    "external-call-v1",
                    self._port.tenant_id,
                    current.execution_id,
                    agent_run_id,
                    item.tool_call_id,
                ),
                current.execution_id,
                ExternalCallStatus.PENDING,
                None,
                paused_at,
                None,
            )
            for item in calls
        )
        committed = await self._port.commit_deferred_frontier(
            current,
            continuation,
            approval_records,
            external_records,
            paused_at,
            producer_generation=producer_generation,
        )
        if committed.status is not ExecutionStatus.WAITING_DEFERRED:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_pause", "reason": "waiting_state_not_committed"},
            )
        _logger.info(
            "deferred execution checkpoint committed: execution=%s approvals=%s calls=%s",
            current.execution_id,
            len(approvals),
            len(calls),
        )
        return committed

    async def recovery_effects(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> tuple[ExecutionRecoveryEffect, ...]:
        return await self._port._recovery_failure_effects(
            execution_id,
            tenant_id=tenant_id,
        )

    async def resolve_tool_effect(
        self,
        execution_id: str,
        request: ResolveToolEffectRequest,
    ) -> ToolEffectResolutionResult:
        current = await self._port.load_execution(
            execution_id,
            tenant_id=request.principal.tenant_id,
        )
        if current is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        if current.status is not ExecutionStatus.RECOVERY_REQUIRED:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        tool = await self._port._get_tool_operation(
            request.operation_id,
            tenant_id=self._port.tenant_id,
        )
        if tool is None or tool.execution_id != execution_id:
            raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)

        result_payload: StoredPayload | None = None
        error_code: str | None = None
        error_payload: StoredPayload | None = None
        record_update: RecordUpdate | None = None
        if isinstance(request.resolution, ToolEffectApplied):
            resolution_kind = "applied"
            target_status = ToolOperationStatus.COMPLETED
            fact = request.resolution.result
            result_payload = await self._port._tool_result_payload(
                current,
                request.operation_id,
                fact,
                timestamp=tool.created_at,
            )
            if (isinstance(current.binding, AgentBindingContract) and current.binding.agent_spec.record
                    and tool.status is ToolOperationStatus.EFFECT_UNKNOWN
                    and tool.capability_ref is not None):
                binding = await self._port.validate_binding(current)
                recording = binding.recording
                tool_id = tool.capability_ref.id
                if recording is not None and recording.matches(tool_id):
                    record_update = recording.prepare_update(tool_id, fact)
        elif isinstance(request.resolution, ToolEffectNotApplied):
            resolution_kind = "not_applied"
            target_status = ToolOperationStatus.PENDING
        elif isinstance(request.resolution, ToolEffectFailed):
            resolution_kind = "failed"
            target_status = ToolOperationStatus.FAILED
            error_code = ErrorCode.TOOL_EXECUTION_FAILED.value
            error_payload = await self._port._tool_resolution_error_payload(current)
        else:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

        payload_digest = (
            result_payload.digest
            if result_payload is not None
            else error_payload.digest
            if error_payload is not None
            else None
        )
        request_digest = canonical_sha256(
            {
                "kind": "tool_effect_resolution",
                "execution_id": execution_id,
                "operation_id": request.operation_id,
                "expected_fence": request.expected_fence,
                "resolution": resolution_kind,
                "payload_digest": payload_digest,
            }
        )
        resolution_operation_id = canonical_sha256(
            {
                "scope": "execution.tool_effect.resolve",
                "tenant_id": self._port.tenant_id,
                "execution_id": execution_id,
                "idempotency_key": request.idempotency_key,
            }
        )
        result_digest = canonical_sha256(
            {
                "operation_id": request.operation_id,
                "fence": request.expected_fence,
                "status": target_status.value,
                "payload_digest": payload_digest,
            }
        )
        now = datetime.now(timezone.utc)
        ledger = OperationLedgerInput(
            resolution_operation_id,
            self._port.tenant_id,
            ResourceKind.TOOL_OPERATION,
            request.operation_id,
            execution_id,
            OperationKind.TOOL_EFFECT_RESOLVE,
            OperationStatus.SUCCEEDED,
            request_digest,
            request.operation_id,
            result_digest,
            None,
            True,
            now,
            now,
        )
        resolved = await self._port._resolve_tool_effect_command(
            execution_id,
            ledger,
            expected_fence=request.expected_fence,
            target_status=target_status,
            result_payload=result_payload,
            error_code=error_code,
            error_payload=error_payload,
            record_update=record_update,
        )
        return ToolEffectResolutionResult(
            operation_id=resolved.tool_operation_id,
            execution_id=resolved.execution_id,
            status=resolved.status,
            fence=resolved.fence,
        )

    async def persist_cancel_intent(
        self,
        execution: ExecutionRecord,
        operation: OperationLedgerInput,
    ) -> OperationLedgerRecord:
        return await self._port._persist_cancel_intent(execution, operation)

    async def reconcile_execution(
        self,
        execution: ExecutionRecord,
        *,
        producer_generation: int | None = None,
        allow_active_recovery: bool = True,
        expected_revision: int | None = None,
        recovery_operation: OperationLedgerInput | None = None,
        admitted_execution: ExecutionRecord | None = None,
        resolved_binding: AgentBinding | None = None,
    ) -> bool:
        if admitted_execution is not None:
            if (producer_generation is None
                    or expected_revision != admitted_execution.revision
                    or execution.execution_id != admitted_execution.execution_id):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_reconciliation", "reason": "admitted_execution_identity_revision_or_generation_mismatch"},
                )
            execution = await self._port._load_admitted_recovery_execution(
                admitted_execution, producer_generation=producer_generation,
                recovery_operation=recovery_operation,
            )
            expected_revision = execution.revision
        if execution.recovery is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_reconciliation", "reason": "recovery_checkpoint_missing"},
            )
        if expected_revision is not None and execution.revision != expected_revision:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if not allow_active_recovery and not (
            execution.status in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
                ExecutionStatus.RECOVERY_REQUIRED,
            }
            or execution.recovery.handoff_phase is not RecoveryHandoffPhase.NONE
            or (
                execution.status is ExecutionStatus.WAITING_DEFERRED
                and execution.recovery_state is ExecutionRecoveryState.WAITING
            )
        ):
            # A SQL reader has no proof that an unhanded-off producer stopped.
            # Only explicit recovery may supersede that producer's generation.
            return False
        if execution.status is ExecutionStatus.RECOVERY_REQUIRED:
            if (
                execution.recovery.handoff_phase is not RecoveryHandoffPhase.NONE
                or execution.recovery_state
                not in {
                    ExecutionRecoveryState.ACTIVE,
                    ExecutionRecoveryState.WAITING,
                }
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_reconciliation", "reason": "recovery_required_checkpoint_state_invalid"},
                )
            return False
        if (
            execution.status
            in {ExecutionStatus.STARTED, ExecutionStatus.CANCELLING}
            and execution.recovery.handoff_phase is RecoveryHandoffPhase.NONE
            and execution.recovery_state
            in {
                ExecutionRecoveryState.ACTIVE,
                ExecutionRecoveryState.WAITING,
            }
        ):
            if execution.status is ExecutionStatus.CANCELLING:
                await self._port._reconcile_cancelled_tool_claims(execution)
            effects, active_claims = await self._port._reconcile_tool_effects(
                execution.execution_id,
                tenant_id=self._port.tenant_id,
            )
            if effects:
                first = effects[0]
                await self._port._commit_recovery_required(
                    execution,
                    AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={
                            "execution_id": execution.execution_id,
                            "operation_id": first.operation_id,
                            "fence": first.fence,
                            "phase": "startup_reconcile",
                            "reason": "tool_receipt_marked_effect_unknown",
                        },
                    ),
                    effects,
                    expected_revision=expected_revision,
                    producer_generation=producer_generation,
                )
                return False
            if active_claims and execution.status is ExecutionStatus.CANCELLING:
                if recovery_operation is not None:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"phase": "execution_recovery", "reason": "cancelling_execution_has_active_tool_claims"},
                    )
                self._port._defer_recovery_reconcile(execution.execution_id)
                _logger.info(
                    "recovery reconciliation deferred by active tool claim: execution=%s count=%s",
                    execution.execution_id,
                    active_claims,
                )
                return False
        if (
            execution.status in {ExecutionStatus.STARTED, ExecutionStatus.CANCELLING}
            and execution.recovery.handoff_phase is RecoveryHandoffPhase.NONE
        ):
            cancel_operations = await self._port._pending_cancel_operations(
                execution.execution_id,
                tenant_id=self._port.tenant_id,
            )
            if cancel_operations:
                if recovery_operation is not None:
                    await self._port._admit_recovery_without_producer(execution, recovery_operation)
                await self._port._complete_recovered_cancel(
                    execution,
                    cancel_operations,
                    expected_revision=expected_revision,
                    producer_generation=producer_generation,
                )
                return False
        if execution.recovery.handoff_phase is not RecoveryHandoffPhase.NONE:
            # Terminal publication uses durable facts, not an executable Agent directory.
            await self._port.terminal_handoff.reconcile(execution)
            return False
        if execution.status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            if execution.session_id is not None:
                await self._port._release_session_execution(execution)
            return False
        if (not execution.restart_checkpoints
                and execution.recovery_state in {ExecutionRecoveryState.ADMITTED, ExecutionRecoveryState.ACTIVE}
                and execution.status is not ExecutionStatus.CANCELLING):
            # Paused continuations and prepared terminal handoffs have their own
            # durable boundaries; interrupted work requires an opted-in checkpoint.
            return False
        if (execution.status is not ExecutionStatus.CANCELLING
                and self._relaunch_guard is not None and not await self._relaunch_guard(execution)):
            _logger.info("recovery relaunch deferred by task deadline: execution=%s", execution.execution_id)
            return False

        async def relaunch() -> bool:
            return await self._relaunch_execution(
                execution, producer_generation=producer_generation,
                expected_revision=expected_revision, recovery_operation=recovery_operation,
                resolved_binding=resolved_binding,
            )

        if execution.status is ExecutionStatus.CANCELLING:
            return await relaunch()
        return await self._port.turn_lifecycle.run_recovery_turn(execution.execution_id, relaunch)

    async def _relaunch_execution(
        self,
        execution: ExecutionRecord,
        *,
        producer_generation: int | None,
        expected_revision: int | None,
        recovery_operation: OperationLedgerInput | None,
        resolved_binding: AgentBinding | None,
    ) -> bool:
        resume: _DeferredResume | None = None
        principal = Principal(
            execution.principal_id,
            self._port.tenant_id,
            execution.principal_kind,
        )
        resolved_binding = await self._port.validate_binding(execution, binding=resolved_binding)
        if execution.recovery_state in {
            ExecutionRecoveryState.ADMITTED,
            ExecutionRecoveryState.ACTIVE,
            ExecutionRecoveryState.WAITING,
        } and not await self._port._reconcile_session_recovery(
            execution, recovery_operation=recovery_operation,
        ):
            return False
        if (
            producer_generation is None
            and execution.recovery_state in {ExecutionRecoveryState.ADMITTED, ExecutionRecoveryState.ACTIVE}
            and execution.status in {ExecutionStatus.PENDING_START, ExecutionStatus.STARTED}
        ):
            await self._port.validate_recovery_inputs(execution, binding=resolved_binding)
        identity = await self._port._recovery_idempotency(execution)
        if (
            execution.recovery_state is ExecutionRecoveryState.ADMITTED
            and execution.status is ExecutionStatus.PENDING_START
        ):
            execution = await self._port._commit_start_recovery_checkpoint(
                execution,
                identity,
            )
        elif execution.status is ExecutionStatus.CANCELLING:
            await self._port._commit_terminal(
                execution,
                ExecutionStatus.CANCELLED,
                None,
                ErrorCode.EXECUTION_CANCELLED.value,
                StopReason.CANCELLED,
                expected_revision=expected_revision,
                producer_generation=producer_generation,
            )
            return False
        elif execution.status is ExecutionStatus.START_UNKNOWN:
            raise AIError(
                ErrorCode.EXECUTION_START_UNKNOWN,
                safe_details={"phase": "execution_recovery", "reason": "execution_start_unknown"},
            )
        elif execution.recovery_state is ExecutionRecoveryState.ADMITTED:
            await self._port._restore_recovery_idempotency(
                execution,
                identity,
                expected_status=IdempotencyStatus.STARTED,
            )
        elif execution.recovery_state is ExecutionRecoveryState.WAITING:
            if execution.status is not ExecutionStatus.WAITING_DEFERRED:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_relaunch", "reason": "execution_not_waiting_deferred"},
                )
            resume = await self.reconcile_waiting_deferred(
                execution,
                binding=resolved_binding,
                recovery_operation=recovery_operation,
            )
            if resume is None:
                return False
            execution = resume.execution
            await self._port._ensure_recovery_idempotency(
                execution,
                expected_status=IdempotencyStatus.STARTED,
            )
        elif execution.recovery_state is ExecutionRecoveryState.ACTIVE:
            if execution.status is not ExecutionStatus.STARTED:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_relaunch", "reason": "active_checkpoint_execution_not_started"},
                )
            await self._port._restore_recovery_idempotency(
                execution,
                identity,
                expected_status=IdempotencyStatus.STARTED,
            )
        else:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_relaunch", "reason": "unexpected_recovery_state"},
            )
        request = ExecutionRequest(
            user_prompt=await self._port.restore_user_input(execution),
            principal=principal,
            idempotency_key=deterministic_id("recovery", execution.execution_id),
            memory_scope=execution.memory_scope,
            mode=execution.mode,
            planning=execution.planning,
            thinking=execution.thinking,
            correlation=execution.correlation,
            tool_response_ref=execution.tool_response_ref,
            tool_effects=execution.tool_effects,
            session_context=execution.session_context,
            resolved_binding=resolved_binding,
        )
        if not self._port._prepare_recovery_relaunch(execution.execution_id):
            if recovery_operation is not None:
                raise AIError(ErrorCode.STORAGE_CONFLICT,
                    safe_details={"phase": "recovery_launch_rejected"})
            return False
        if resume is not None:
            producer_generation = resume.producer_generation
        elif producer_generation is None and (
            execution.recovery_state is ExecutionRecoveryState.ACTIVE
            or (execution.recovery_state is ExecutionRecoveryState.ADMITTED and expected_revision is not None)
        ):
            admitted = execution.recovery_state is ExecutionRecoveryState.ADMITTED
            producer_generation = execution.revision + 1
            execution = await self._port._commit_recovery_resume(
                execution, recovery_operation=recovery_operation,
            )
            if not admitted:
                self._port._publish_recovery_resumed(execution.execution_id, execution.event_seq)
        await self._port.launch(
            request, execution, resume=resume,
            producer_generation=producer_generation,
            recovery_operation=recovery_operation,
        )
        _logger.info(
            "local recovery execution relaunched: tenant=%s execution=%s",
            self._port.tenant_id,
            execution.execution_id,
        )
        return True

    async def recover_execution(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        expected_revision: int,
        recovery_operation: OperationLedgerInput | None = None,
    ) -> tuple[ExecutionRecord, bool]:
        current = await self._port.load_execution(
            execution_id,
            tenant_id=tenant_id,
        )
        if current is None:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        if current.revision != expected_revision or current.status not in {
            ExecutionStatus.RECOVERY_REQUIRED,
            ExecutionStatus.PENDING_START,
            ExecutionStatus.STARTED,
            ExecutionStatus.CANCELLING,
            ExecutionStatus.FINALIZING,
            ExecutionStatus.WAITING_DEFERRED,
        }:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if current.status is ExecutionStatus.WAITING_DEFERRED:
            launched = await self.reconcile_execution(
                current, expected_revision=expected_revision,
                recovery_operation=recovery_operation,
            )
            latest = await self._port.load_execution(execution_id, tenant_id=tenant_id)
            if latest is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_recovery", "reason": "waiting_execution_readback_missing"},
                )
            if not launched and (
                latest.status is ExecutionStatus.CANCELLING
                or self._deferred_attempt_advanced(current, latest)
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            return latest, launched
        if current.status is ExecutionStatus.FINALIZING or _is_standalone_prepared_terminal(current):
            if (current.recovery is None or current.recovery.terminal_handoff is None
                    or current.recovery.handoff_phase is RecoveryHandoffPhase.NONE):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_recovery", "reason": "terminal_handoff_missing"},
                )
            if recovery_operation is not None:
                await self._port._admit_recovery_without_producer(current, recovery_operation)
            return await self._port.terminal_handoff.reconcile(current), False
        if current.status is ExecutionStatus.CANCELLING:
            await self._port._reconcile_cancelled_tool_claims(current)
        unresolved, _ = await self._port._reconcile_tool_effects(
            execution_id,
            tenant_id=tenant_id,
        )
        if unresolved:
            first = unresolved[0]
            error = AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={
                    "execution_id": execution_id,
                    "operation_id": first.operation_id,
                    "fence": first.fence,
                    "phase": "execution_recover",
                    "reason": "tool_receipt_marked_effect_unknown",
                },
            )
            if current.status is not ExecutionStatus.RECOVERY_REQUIRED:
                await self._port._commit_recovery_required(
                    current, error, unresolved, expected_revision=current.revision,
                )
            raise error
        if not current.restart_checkpoints:
            raise AIError(
                ErrorCode.CAPABILITY_REQUIRED_MISSING,
                retryable=False,
                safe_details={
                    "execution_id": execution_id,
                    "capability": "runtime.restart-checkpoints",
                },
            )
        if current.recovery is None and current.status is ExecutionStatus.PENDING_START:
            raise AIError(ErrorCode.EXECUTION_NOT_READY, safe_details={"phase": "execution_recover_unprepared_start"})
        if (
            current.recovery is None
            or current.recovery_state
            not in {
                ExecutionRecoveryState.ADMITTED,
                ExecutionRecoveryState.ACTIVE,
                ExecutionRecoveryState.WAITING,
            }
            or current.recovery.handoff_phase is not RecoveryHandoffPhase.NONE
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_recovery", "reason": "resumable_checkpoint_state_invalid"},
            )
        cancel_operations = await self._port._pending_cancel_operations(
            execution_id,
            tenant_id=tenant_id,
        )
        if cancel_operations or current.status is ExecutionStatus.CANCELLING:
            self._port._reset_local_producer(execution_id)
            if recovery_operation is not None:
                await self._port._admit_recovery_without_producer(current, recovery_operation)
            cancelled = await self._port._complete_recovered_cancel(
                current, cancel_operations, expected_revision=current.revision,
            )
            return cancelled, False

        async def resume() -> tuple[ExecutionRecord, bool]:
            return await self._resume_execution(
                current, tenant_id=tenant_id, recovery_operation=recovery_operation,
            )

        return await self._port.turn_lifecycle.run_recovery_turn(execution_id, resume)

    async def _resume_execution(
        self,
        current: ExecutionRecord,
        *,
        tenant_id: str,
        recovery_operation: OperationLedgerInput | None,
    ) -> tuple[ExecutionRecord, bool]:
        execution_id = current.execution_id
        self._port._reset_local_producer(execution_id)
        if current.recovery_state is ExecutionRecoveryState.ADMITTED:
            launched = await self.reconcile_execution(
                current, expected_revision=current.revision,
                recovery_operation=recovery_operation,
            )
            latest = await self._port.load_execution(execution_id, tenant_id=tenant_id)
            if latest is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "execution_resume", "reason": "admitted_execution_readback_missing"},
                )
            if (
                recovery_operation is not None and not launched
                and latest.status not in {ExecutionStatus.CANCELLED, ExecutionStatus.FAILED}
            ):
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "execution_recovery", "reason": "latest_recovery_launch_not_confirmed"},
                )
            return latest, launched
        resolved_binding = await self._port.validate_recovery_inputs(current)
        resumed = await self._port._commit_recovery_resume(
            current, recovery_operation=recovery_operation,
        )
        self._port._publish_recovery_resumed(
            execution_id,
            resumed.event_seq,
        )
        launched = await self.reconcile_execution(
            resumed, producer_generation=current.revision + 1,
            expected_revision=resumed.revision,
            recovery_operation=recovery_operation,
            admitted_execution=resumed,
            resolved_binding=resolved_binding,
        )
        latest = await self._port.load_execution(
            execution_id,
            tenant_id=tenant_id,
        )
        if latest is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "execution_resume", "reason": "resumed_execution_readback_missing"},
            )
        if (
            recovery_operation is not None and not launched
            and latest.status not in {ExecutionStatus.CANCELLED, ExecutionStatus.FAILED}
        ):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "execution_recovery", "reason": "latest_recovery_launch_not_confirmed"},
            )
        return latest, launched

    async def reconcile_waiting_deferred(
        self,
        execution: ExecutionRecord,
        *,
        binding: AgentBinding | None = None,
        recovery_operation: OperationLedgerInput | None = None,
    ) -> _DeferredResume | None:
        current = await self._port.load_recovery_execution(
            execution.execution_id, tenant_id=self._port.tenant_id,
        )
        if current is None or current.recovery is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_reconciliation", "reason": "execution_or_recovery_missing"},
            )
        if current.status is ExecutionStatus.CANCELLING:
            return None
        if self._deferred_attempt_advanced(execution, current):
            return None
        if (
            current.status is not ExecutionStatus.WAITING_DEFERRED
            or current.recovery != execution.recovery
            or current.recovery_state is not ExecutionRecoveryState.WAITING
            or current.recovery.pending_tools is None
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_reconciliation", "reason": "waiting_state_or_pending_tools_mismatch"},
            )
        continuation = current.recovery.pending_tools
        resolved = await self._load_deferred_results(current, continuation)
        if resolved is None:
            return None
        deferred_results = resolved
        checkpoint = await self._port.load_interrupted_checkpoint(
            continuation.source_agent_run_id, execution=current,
        )
        if checkpoint.output_retries_used is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_reconciliation", "reason": "output_retry_count_missing"},
            )
        binding = await self._port.validate_recovery_inputs(current, binding=binding)
        try:
            resumed_execution = await self._port.claim_deferred_resume(
                current, recovery_operation=recovery_operation,
            )
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_CONFLICT:
                raise
            observed = await self._port.load_recovery_execution(
                execution.execution_id, tenant_id=self._port.tenant_id,
            )
            if observed is not None and self._deferred_attempt_advanced(execution, observed):
                return None
            raise
        return _DeferredResume(
            resumed_execution, tuple(checkpoint.messages if checkpoint.context_messages is None
                                     else checkpoint.context_messages),
            deferred_results, current.revision + 1,
            binding, checkpoint.output_retries_used,
        )

    async def _load_deferred_results(
        self, execution: ExecutionRecord, continuation: PendingToolContinuation, *, settled_only: bool = False,
    ) -> DeferredToolResults | None:
        deferred_results = DeferredToolResults()
        for pending in continuation.approvals:
            approval_id = deferred_resource_id(
                "approval-v1",
                self._port.tenant_id,
                execution.execution_id,
                continuation.source_agent_run_id,
                pending.tool_call_id,
            )
            record = await self._port.load_approval(
                approval_id,
                tenant_id=self._port.tenant_id,
            )
            if record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "deferred_approval", "reason": "approval_record_missing"},
                )
            if record.status is ApprovalStatus.PENDING:
                return None
            arguments = await self._port.read_deferred_payload(
                pending.arguments_payload
            )
            if record.status is ApprovalStatus.APPROVED:
                deferred_results.approvals[pending.tool_call_id] = ToolApproved(
                    override_args=arguments
                )
            elif record.status in {
                ApprovalStatus.DENIED,
                ApprovalStatus.CANCELLED,
            }:
                if not settled_only:
                    await self._port.settle_denied_tool_result(
                        execution, continuation.source_agent_run_id, pending.tool_call_id, record,
                    )
                deferred_results.approvals[pending.tool_call_id] = ToolDenied(
                    message=record.decision_message or "The tool call was denied."
                )
            else:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "deferred_approval", "reason": "unexpected_approval_state"},
                )
            deferred_results.metadata[pending.tool_call_id] = dict(
                record.resolution_metadata
            )
        for pending in continuation.calls:
            call_id = deferred_resource_id(
                "external-call-v1",
                self._port.tenant_id,
                execution.execution_id,
                continuation.source_agent_run_id,
                pending.tool_call_id,
            )
            record = await self._port.load_external_call(
                call_id,
                tenant_id=self._port.tenant_id,
            )
            if record is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "deferred_external_call", "reason": "external_call_record_missing"},
                )
            if record.status is ExternalCallStatus.PENDING:
                return None
            if record.status is not ExternalCallStatus.SUPPLIED:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "deferred_external_call", "reason": "result_not_supplied"},
                )
            if record.result_payload is None or record.resolution_kind is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "deferred_external_call", "reason": "result_payload_or_resolution_missing"},
                )
            result = await self._port.read_deferred_payload(record.result_payload)
            if not settled_only:
                await self._port.settle_external_tool_result(
                    execution, continuation.source_agent_run_id, pending.tool_call_id, record, result,
                )
            if record.resolution_kind == "succeeded":
                deferred_results.calls[pending.tool_call_id] = result
            elif record.resolution_kind == "retry":
                if not isinstance(result, str):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "deferred_external_call", "reason": "retry_result_not_text"},
                    )
                deferred_results.calls[pending.tool_call_id] = PydanticToolControlCapability.build_model_retry(result)
            elif record.resolution_kind == "failed":
                if not isinstance(result, str):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "deferred_external_call", "reason": "failed_result_not_text"},
                    )
                deferred_results.calls[pending.tool_call_id] = PydanticToolControlCapability.build_tool_failed(result)
            else:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "deferred_external_call", "reason": "unrecognized_resolution_kind"},
                )
            deferred_results.metadata[pending.tool_call_id] = dict(
                record.resolution_metadata
            )
        return deferred_results

    async def restore_resumed_deferred(
        self, execution: ExecutionRecord, *,
        history: tuple[ModelMessage, ...], producer_generation: int, binding: AgentBinding,
        output_retries_used: int,
    ) -> _DeferredResume:
        if (execution.recovery_state is not ExecutionRecoveryState.ACTIVE
                or execution.recovery is None or execution.recovery.pending_tools is None):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_resume", "reason": "active_checkpoint_or_pending_tools_missing"},
            )
        resolved = await self._load_deferred_results(execution, execution.recovery.pending_tools)
        if resolved is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_resume", "reason": "resolved_results_missing"},
            )
        return _DeferredResume(
            execution, history, resolved, producer_generation, binding, output_retries_used,
        )

    def _deferred_attempt_advanced(
        self, execution: ExecutionRecord, current: ExecutionRecord,
    ) -> bool:
        return (
            current.revision > execution.revision
            and current.agent_run_seq > execution.agent_run_seq
            and current.recovery is not None
            and execution.recovery is not None
            and current.recovery.agent_run_id is not None
            and current.recovery.agent_run_id != execution.recovery.agent_run_id
        )

    async def reconcile_deferred(
        self,
        execution_id: str,
        *,
        tenant_id: str,
    ) -> _DeferredResume | None:
        if tenant_id != self._port.tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        execution = await self._port.load_recovery_execution(
            execution_id,
            tenant_id=tenant_id,
        )
        if (
            execution is None
            or execution.recovery is None
            or execution.status is not ExecutionStatus.WAITING_DEFERRED
            or execution.recovery_state is not ExecutionRecoveryState.WAITING
            or execution.recovery.pending_tools is None
        ):
            return None

        async def resume() -> _DeferredResume | None:
            return await self.reconcile_waiting_deferred(execution)

        return await self._port.turn_lifecycle.run_recovery_turn(execution_id, resume)

    async def reconcile(self, *, allow_active_recovery: bool = True) -> None:
        """Reconcile each recoverable execution once per startup page."""
        cursor: str | None = None
        while True:
            page = await self._port._list_recoverable_executions(
                cursor=cursor,
            )
            for execution in page.items:
                if execution.recovery_state is ExecutionRecoveryState.COMPLETED:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "execution_reconciliation", "reason": "unresolved_execution_has_completed_checkpoint"},
                    )
                try:
                    await self.reconcile_execution(
                        execution, allow_active_recovery=allow_active_recovery,
                    )
                except AIError as error:
                    if (
                        error.code is ErrorCode.STORAGE_CONFLICT
                        and error.safe_details.get("phase") in {
                            "turn_recovery_busy", "subagent_parent_unavailable",
                        }
                    ):
                        continue
                    if error.code is not ErrorCode.AGENT_BINDING_UNAVAILABLE:
                        raise
                    if error.safe_details.get("reason") == "workspace_mismatch":
                        raise
                    _logger.warning(
                        "recovery reconciliation deferred: execution=%s",
                        execution.execution_id,
                    )
            if page.next_cursor is None:
                return
            cursor = page.next_cursor
