#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-owned tool authorization and durable operation contracts."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import uuid4
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import TypeAdapter
from pydantic_ai_harness.step_persistence import RunRecord, StepEvent, StepStore, ToolEffectRecord
from linktools.core import environ
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.tools import RunContext as PydanticRunContext, ToolDefinition

from ..core import (
    ApprovalStatus,
    ExternalCallStatus,
    deterministic_id,
    JsonValue,
    ToolOperationStatus,
    canonical_json_bytes,
    canonical_sha256,
    normalize_json_value,
    validate_resource_id,
    validate_tenant_id,
)
from ..capability import PydanticToolControlCapability, ToolCallFailed, ToolCallRetry
from ..errors import AIError, ErrorCode
from ..storage import (
    ObjectStore,
    StoredPayload,
)
from ..model.messages import decode_model_messages, encode_model_messages
from ..persistence.objects import ObjectKeyFactory, put_runtime_object, read_runtime_object
from ..model.attachments import read_attachment_payload, store_attachment_payload
from ..persistence import NativeToolErrorReference, PersistenceDomain, SqlStepStore
from ..persistence.state import Observed
from ..persistence.contracts import ToolOperationAdmission
from ..spec import CapabilityRef
from ..persistence.durability import CommitObservation, DurableCommitState, await_owned_task, run_durable_commit
from ..persistence.contracts import (
    ApprovalRecord, ExternalCallRecord, ToolOperationRecord, ToolStateRepository,
    decode_tool_operation_failure,
    decode_tool_operation_failure_receipt, deferred_resource_id,
)
from ..execution import tool_operation_id, TOOL_OPERATION_ID_METADATA_KEY

if TYPE_CHECKING:
    from ..agent import AgentRecording
    from ..execution import ExecutionRecord, PendingDeferredCall
    from ..persistence.state import StateStore, StateTransaction
    from ..persistence.turns import SessionTurnKey

_logger = environ.get_logger("ai.runtime.tool")


TOOL_CAPABILITY_REF_METADATA_KEY = "linktools.ai.capability_ref"
_INTERRUPTED_TOOL_RECEIPT = "linktools.ai.interrupted_tool_receipt"
_INTERRUPTED_TOOL_MESSAGE = "Task interrupted; tool outcome unknown. Do not retry this tool call automatically."


def tool_capability_ref(tool: ToolDefinition) -> CapabilityRef | None:
    """Read the execution identity carried by the provided native definition."""
    value = (tool.metadata or {}).get(TOOL_CAPABILITY_REF_METADATA_KEY)
    return None if value is None else CapabilityRef.from_payload(value)


async def settle_canonical_deferred_leaf(
    repository: ToolStateRepository, *, checkpoint_objects: ObjectStore, namespace: str, tenant_id: str,
    turn_id: str, generation: int, pending: "PendingDeferredCall", resolution: ApprovalRecord | ExternalCallRecord,
    external_value: object = None,
) -> ToolOperationRecord:
    """Publish a resolved leaf in the already-held waiting-turn receipt boundary."""
    if resolution.execution_id != turn_id:
        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

    if isinstance(resolution, ApprovalRecord):
        identity = deferred_resource_id("approval-v1", tenant_id, turn_id, turn_id, pending.tool_call_id)
        if (resolution.approval_id != identity
                or resolution.status not in {ApprovalStatus.DENIED, ApprovalStatus.CANCELLED}):
            raise AIError(ErrorCode.APPROVAL_CONFLICT)
        kind = "failed"
        value = resolution.decision_message or "The tool call was denied."
    else:
        identity = deferred_resource_id("external-call-v1", tenant_id, turn_id, turn_id, pending.tool_call_id)
        if (resolution.call_id != identity or resolution.status is not ExternalCallStatus.SUPPLIED
                or resolution.result_payload is None or resolution.supplied_at is None
                or resolution.resolution_kind not in {"succeeded", "retry", "failed"}):
            raise AIError(ErrorCode.EXTERNAL_RESULT_CONFLICT)
        kind = resolution.resolution_kind
        value = external_value

    current = await repository.get_operation(pending.operation_id, tenant_id=tenant_id)
    if current is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "deferred_tool_settlement", "reason": "tool_operation_record_missing"},
        )
    if (
        current.execution_id != turn_id or current.agent_run_id != turn_id
        or current.tool_call_id != pending.tool_call_id or current.tool_name != pending.tool_name
        or current.producer_generation != generation or current.owner is not None
    ):
        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

    result = error_code = error_payload = None
    if kind == "succeeded":
        # The canonical timestamp comes from the already persisted receipt,
        # making repeated settlement byte-for-byte equivalent.
        encoded = encode_model_messages((ModelRequest(parts=[
            ToolReturnPart("runtime", value, tool_call_id=pending.operation_id, timestamp=resolution.supplied_at),
        ]),))
        keys = ObjectKeyFactory(namespace)
        result = await store_attachment_payload(
            encoded, format="model-messages", write_object=lambda body: put_runtime_object(
                checkpoint_objects, keys, PersistenceDomain.CHECKPOINT, tenant_id, body,
            ),
        )
        if result is None:
            result = StoredPayload.inline_bytes(encoded)
    else:
        if not isinstance(value, str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "deferred_tool_settlement", "reason": "succeeded_result_not_text"},
            )
        error_code, error_payload = _encode_tool_failure(
            ToolCallRetry(value) if kind == "retry" else ToolCallFailed(value),
        )

    return await repository.settle_deferred_result(
        current, result_payload=result, error_code=error_code, error_payload=error_payload,
    )


def _encode_tool_failure(error: ToolCallRetry | ToolCallFailed) -> tuple[str, StoredPayload]:
    if isinstance(error, ToolCallRetry):
        code = ErrorCode.TOOL_RETRY_REQUIRED.value
        kind = "tool_call_rejected"
    elif isinstance(error, ToolCallFailed):
        code = ErrorCode.TOOL_EXECUTION_FAILED.value
        kind = "tool_call_failed"
    else:
        raise TypeError("tool failure must be a LinkTools tool signal")
    receipt: dict[str, JsonValue] = {"version": 1, "kind": kind, "message": error.message}
    if isinstance(error, ToolCallFailed) and error.details is not None:
        receipt["details"] = error.details
    return code, StoredPayload.inline_bytes(canonical_json_bytes(receipt))


@dataclass(frozen=True, slots=True)
class ToolOperationDecision:
    """Admission result shared by every runtime-owned tool adapter."""

    operation_id: str
    owner: str
    fence: int
    replay_safe: bool
    cached_result: JsonValue = None
    has_cached_result: bool = False
    cached_error: ToolCallRetry | ToolCallFailed | None = None
    budget_admitted: bool = False
    staged: bool = False
    capability_ref: CapabilityRef | None = None
    record_result: bool = True


class PendingToolOperations(Protocol):
    """The existing volatile turn owns these facts until its source boundary."""

    def pending_tool_operations(self) -> tuple[ToolOperationRecord, ...] | None: ...
    async def stage_tool_operation(self, request: ToolOperationAdmission) -> ToolOperationRecord | None: ...
    async def settle_tool_operation(
        self, operation_id: str, *, owner: str, fence: int, status: ToolOperationStatus,
        result_payload: StoredPayload | None = None, error_code: str | None = None,
        error_payload: StoredPayload | None = None,
    ) -> bool: ...
    async def materialize_tool_operations(self) -> None: ...


class ToolOperationBridge(Protocol):
    async def record_tool_effect(self, record: ToolEffectRecord) -> None: ...

    async def get_tool_effect(
        self, *, run_id: str, tool_call_id: str,
    ) -> ToolEffectRecord | None: ...

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]: ...

    @property
    def cancellation_requested(self) -> bool: ...

    async def begin(
        self,
        ctx: PydanticRunContext[None],
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        replay_safe: bool,
        *,
        capability_ref: CapabilityRef | None = None,
    ) -> ToolOperationDecision | None: ...


    async def require_active(self) -> None: ...

    async def require_fresh_control(self) -> None: ...

    async def complete(self, decision: ToolOperationDecision, result: Any) -> bool: ...

    async def fail(
        self,
        decision: ToolOperationDecision,
        error: ToolCallRetry | ToolCallFailed,
    ) -> bool: ...

    async def unknown(
        self, decision: ToolOperationDecision, error: BaseException
    ) -> None: ...

    async def defer(self, decision: ToolOperationDecision) -> bool: ...

    async def existing_call_ids(
        self,
        tool_call_ids: Sequence[str],
    ) -> frozenset[str]: ...

    async def list_operations(self) -> tuple[ToolOperationRecord, ...]: ...


from ..persistence.contracts import ToolStateRepository


class _ToolOperationRuntimeRepository(Protocol):
    async def observe_operation(self, tool_operation_id: str, *, tenant_id: str) -> Observed[ToolOperationRecord] | None: ...

    async def share_published_error(
        self, tool_operation_id: str, *, tenant_id: str, source: NativeToolErrorReference,
    ) -> None: ...

    async def record_tool_effect(
        self, effect: ToolEffectRecord, *, execution_id: str,
        tool_operation_id: str, binding_digest: str,
        recovery_agent_run_id: str | None = None,
        observed: Observed[ToolOperationRecord] | None = None,
    ) -> Observed[ToolOperationRecord]: ...

    async def admit(self, request: ToolOperationAdmission) -> ToolOperationRecord: ...

    async def has_by_agent_run(self, agent_run_id: str, *, tenant_id: str) -> bool: ...

    async def list_by_execution(
        self, execution_id: str, *, tenant_id: str
    ) -> tuple[ToolOperationRecord, ...]: ...

    async def get_operations(self, operation_ids: Sequence[str], *, tenant_id: str) -> tuple[ToolOperationRecord, ...]: ...
    async def get_operation(self, operation_id: str, *, tenant_id: str) -> ToolOperationRecord | None: ...

    async def list_by_agent_run(
        self,
        agent_run_id: str,
        *,
        tenant_id: str,
        execution_id: str | None = None,
        recovery_agent_run_id: str | None = None,
    ) -> tuple[ToolOperationRecord, ...]: ...

    async def mark_effect_unknown(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
        error_code: "str | None",
    ) -> ToolOperationRecord: ...

    async def complete_payload(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
        result_payload: StoredPayload,
    ) -> ToolOperationRecord: ...

    async def fail_payload(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
        error_code: str,
        error_payload: StoredPayload,
    ) -> ToolOperationRecord: ...

    async def defer(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
    ) -> ToolOperationRecord: ...


class _ToolTerminalCommands(Protocol):
    async def commit_tool_admission(
        self,
        request: ToolOperationAdmission,
        *, observed: Observed[ToolOperationRecord] | None = None,
    ) -> Observed[ToolOperationRecord]: ...

    async def commit_tool_terminal(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
        observed: Observed[ToolOperationRecord] | None = None,
        result_payload: "StoredPayload | None" = None,
        error_code: "str | None" = None,
        error_payload: "StoredPayload | None" = None,
    ) -> tuple[Observed[ToolOperationRecord], bool]: ...

    async def commit_tool_deferred(
        self,
        tool_operation_id: str,
        *,
        tenant_id: str,
        owner: str,
        fence: int,
    ) -> ToolOperationRecord: ...


class ToolAdmissionBoundary(Protocol):
    async def __call__(
        self, request: ToolOperationAdmission, *,
        observed: Observed[ToolOperationRecord] | None,
        event: StepEvent, known_new: bool,
    ) -> Observed[ToolOperationRecord]: ...


RecordUpdate = Callable[[Mapping[str, JsonValue] | None], Mapping[str, JsonValue]]


class ToolTerminalBoundary(Protocol):
    async def __call__(
        self, tool_operation_id: str, *, tenant_id: str, owner: str, fence: int,
        observed: Observed[ToolOperationRecord] | None, event: StepEvent,
        result_payload: StoredPayload | None = None,
        error_code: str | None = None, error_payload: StoredPayload | None = None,
        record_update: RecordUpdate | None = None,
    ) -> tuple[Observed[ToolOperationRecord], bool]: ...


class ToolUnknownBoundary(Protocol):
    async def __call__(
        self, tool_operation_id: str, *, tenant_id: str, owner: str, fence: int,
        error_code: str, event: StepEvent,
    ) -> ToolOperationRecord: ...


class RuntimeToolOperationBridge:
    """Coordinate one worker's validated tool calls with ToolOperation state."""

    def __init__(
        self,
        repository: _ToolOperationRuntimeRepository,
        checkpoint_objects: ObjectStore,
        *,
        namespace: str,
        tenant_id: str,
        execution_id: str,
        agent_run_id: str,
        binding_digest: str,
        owner: str,
        background_tasks: "set[asyncio.Task[object]]",
        recovery_agent_run_id: "str | None" = None,
        terminal_commands: "_ToolTerminalCommands | None" = None,
        producer_generation: int | None = None,
        before_effect: Callable[[], Awaitable[None]] | None = None,
        require_active: Callable[[], Awaitable[None]] | None = None,
        require_fresh_control: Callable[[], Awaitable[None]] | None = None,
        fresh_execution: bool = False,
        budget_scope_id: str | None = None,
        pending_tools: PendingToolOperations | None = None,
        operation_ids: Mapping[str, str] | None = None,
        split_approval_ref: CapabilityRef | None = None,
        recording: "AgentRecording | None" = None,
        read_execution: "Callable[[], Awaitable[Observed[ExecutionRecord] | None]] | None" = None,
    ) -> None:
        self._repository = repository
        self._recording = recording
        self._read_execution = read_execution
        self._checkpoint_objects = checkpoint_objects
        self._object_keys = ObjectKeyFactory(namespace)
        self._tenant_id = validate_tenant_id(tenant_id)
        self._execution_id = validate_resource_id(execution_id)
        self._agent_run_id = agent_run_id
        self._binding_digest = binding_digest
        self._owner = owner
        self._background_tasks = background_tasks
        self._recovery_agent_run_id = recovery_agent_run_id
        self._operation_ids = dict(operation_ids or {})
        self._operation_observer: Callable[[str, str], None] | None = None
        self._fresh_execution = fresh_execution
        self._terminal_commands = terminal_commands
        self._budget_scope_id = budget_scope_id
        self._canonical_budget = None
        self._pending_tools = pending_tools
        self._split_approval_ref = split_approval_ref
        if pending_tools is not None and (budget_scope_id is not None or recovery_agent_run_id is not None):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if budget_scope_id is not None and (terminal_commands is None or producer_generation is None):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        self._producer_generation = producer_generation
        self._before_effect = before_effect
        self._require_active = require_active
        self._require_fresh_control = require_fresh_control
        self._cancellation_requested = False
        self._admission_boundary: ToolAdmissionBoundary | None = None
        self._terminal_boundary: ToolTerminalBoundary | None = None
        self._unknown_boundary: ToolUnknownBoundary | None = None
        self._tool_events: dict[str, StepEvent] = {}
        self._admission_attempts: set[str] = set()
        self._native_step_store: StepStore | None = None
        self._canonical_defer = None
        self._canonical_pause = None
        self._native_run: RunRecord | None = None
        self._canonical_event_projection: Callable[[StepEvent], StepEvent] | None = None
        self._canonical_event_writer: Callable[[StepEvent], Awaitable[None]] | None = None
        self._prepared_boundaries: tuple[ToolAdmissionBoundary, ToolTerminalBoundary, ToolUnknownBoundary | None] | None = None
        if producer_generation is not None and terminal_commands is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        self._effect_receipts: dict[str, Observed[ToolOperationRecord]] = {}
        self._reported_interruptions: dict[str, ToolOperationRecord] = {}
        self._missing_interruptions: dict[str, str] = {}
        self._decisions: dict[tuple[str, str], ToolOperationDecision] = {}
        self._decision_fingerprints: dict[tuple[str, str], tuple[str, str]] = {}

    def records_tool(self, ref: CapabilityRef | None) -> bool:
        return ref is not None and self._recording is not None and self._recording.matches(ref.id)

    @property
    def boundary_bound(self) -> bool:
        return self._admission_boundary is not None and self._terminal_boundary is not None

    def confirm_native_run(self, record: RunRecord) -> None:
        """Retain the confirmed native lineage for this run's leaf events."""
        if record.run_id != self._agent_run_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        self._native_run = replace(record, metadata=dict(record.metadata))

    def prepare_boundaries(self, *, admission: ToolAdmissionBoundary, terminal: ToolTerminalBoundary,
                           unknown: ToolUnknownBoundary | None = None) -> None:
        """Offer same-group callbacks until the actual native capability is bound."""
        if self.boundary_bound or self._prepared_boundaries is not None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._prepared_boundaries = admission, terminal, unknown

    def attach_native_step_store(self, store: StepStore) -> None:
        """Attach native event publication; separate stores use explicit split writes."""
        if self._native_step_store is not None and self._native_step_store is not store:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._native_step_store = store
        if not self.boundary_bound:
            admission, terminal, unknown = self._prepared_boundaries or (self._split_admission, self._split_terminal, None)
            self.bind_boundaries(admission=admission, terminal=terminal, unknown=unknown)
        self._prepared_boundaries = None

    _settled_split_resume = False
    _split_approved_operation: ToolOperationRecord | None = None
    _split_approval_args: tuple[str, str, bool, dict[str, Any]] | None = None

    @property
    def split_approval_ref(self) -> CapabilityRef | None:
        """The admitted tool identity for the split-store approval route."""
        return self._split_approval_ref

    def prepare_split_resume(
        self, *, settled_only: bool, approval: tuple[ToolStateRepository, ToolOperationRecord] | None,
        require_active: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Bind a proven split-store checkpoint before its tool boundary executes."""
        if approval is not None:
            repository, pending = approval
            if repository is not self._repository or self._split_approval_ref != pending.capability_ref:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            self._split_approved_operation = pending
            self._operation_ids[pending.tool_call_id] = pending.tool_operation_id
            self._require_active = require_active
        self._settled_split_resume = settled_only

    def require_settled_split_approval(self, pending: ToolOperationRecord, *, generation: int) -> None:
        """Require the recovered approval's exact terminal effect before publication."""
        observed = self._effect_receipts.get(pending.tool_call_id)
        settled = None if observed is None else observed.value
        if (settled is None
                or (settled.tool_operation_id, settled.owner, settled.fence, settled.producer_generation)
                != (pending.tool_operation_id, self._owner, pending.fence + 1, generation)
                or settled.status not in (ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED)):
            raise AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={"phase": "tool_checkpoint_resume", "reason": "settled_receipt_missing_or_mismatched"},
            )

    def finish_split_resume(self) -> None:
        """Stop accepting the recovered approval after checkpoint publication."""
        self._split_approved_operation = None

    def require_split_tool_approval(
        self, *, call_id: str | None, name: str, tool_def: ToolDefinition, approved: bool,
    ) -> ToolOperationRecord | None:
        if not self._settled_split_resume and self._split_approval_ref is None:
            return None
        pending = self._split_approved_operation
        if (pending is None or not approved
                or (call_id, name) != (pending.tool_call_id, pending.tool_name)
                or tool_capability_ref(tool_def) != pending.capability_ref):
            # A later model-proposed call never acquires this approval.
            raise AIError(ErrorCode.EXECUTION_NOT_READY)
        return pending

    def _capture_split_approval(self, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]) -> None:
        from ..capability import tool_effect_policy_from_metadata

        if tool_def.kind != "unapproved" or self._split_approval_ref is None:
            return
        if tool_capability_ref(tool_def) != self._split_approval_ref or call.tool_name != tool_def.name:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        policy = tool_effect_policy_from_metadata(tool_def.metadata, require=True)
        self._split_approval_args = call.tool_call_id, call.tool_name, policy == "replay_safe", _portable_arguments(args)

    async def _consume_split_approval(self, call: ToolCallPart) -> ToolOperationRecord:
        captured, ref = self._split_approval_args, self._split_approval_ref
        if (captured is None or ref is None or self._producer_generation != 1
                or (call.tool_call_id, call.tool_name) != captured[:2]):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "tool_admission", "reason": "captured_approval_identity_not_confirmed"},
            )
        return await self._pending_tool_record(call, captured[3], replay_safe=captured[2], capability_ref=ref)

    def configure_canonical_budget(self, scope_id: str, repository) -> None:
        if self._canonical_event_writer is None or self._budget_scope_id is not None or self._decisions:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        self._canonical_budget = repository
        self._budget_scope_id = scope_id

    def prepare_canonical_boundaries(
        self, native: SqlStepStore, *, state_store: "StateStore", key: "SessionTurnKey", generation: int,
        guard: Callable[["StateTransaction"], Awaitable[None]],
        prepare_event: Callable[[StepEvent], StepEvent],
        resuming_approval: Callable[[str], tuple["StateStore", Callable[..., Awaitable[Observed[ToolOperationRecord]]]]
                                    | None] | None = None,
    ) -> None:
        """Bind leaf ownership to an admitted canonical turn, not an Execution producer."""

        repository = self._repository
        group = state_store.storage_group
        if (not isinstance(repository, ToolStateRepository) or repository.state_store.storage_group is not group
                or self._execution_id != key.turn_id or self._pending_tools is not None
                or self._terminal_commands is not None or self._producer_generation is not None
                or self._decisions or self._native_step_store is not None):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        members = tuple(dict.fromkeys((state_store, repository.state_store)))

        async def publish_event(event: StepEvent) -> None:
            if event.run_id != self._agent_run_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            prepared = await native.prepare_step(events=(prepare_event(event),))
            async def write(transaction):
                return await native.write_prepared_step(transaction.transaction(state_store), prepared, turn_guard=guard)
            receipt = await group.mutate((state_store,), write)
            native.confirm_prepared_step(receipt)

        async def admit(request, *, observed, event, known_new):
            if (request.execution_id != key.turn_id or request.producer_generation != generation
                    or request.agent_run_id != self._agent_run_id or event.run_id != self._agent_run_id):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            prepared = await native.prepare_step(events=(prepare_event(event),))

            budget = self._canonical_budget
            admitted_scope = self._budget_scope_id
            budget_receipt = uuid4().hex if budget is not None else None
            participants = members
            approved = None if resuming_approval is None else resuming_approval(self._tenant_id)
            if approved is not None:
                approval_store, _ = approved
                if budget is not None or approval_store.storage_group is not group:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                participants = tuple(dict.fromkeys((*participants, approval_store)))
                await self.require_active()
            if budget is not None:
                if budget.state_store.storage_group is not group or admitted_scope is None:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                participants = tuple(dict.fromkeys((*members, budget.state_store)))

            async def write(transaction):
                # The tool receipt and its start event commit in the same
                # transaction that proves this generation still may dispatch.
                if approved is None:
                    await guard(transaction.transaction(state_store))
                    effect = await repository.admit_in_transaction(
                        transaction.transaction(repository.state_store), request, observed=observed, known_new=known_new,
                    )
                else:
                    # This port rejects any operation other than the retained
                    # approved leaf, including duplicate/unknown claims.
                    effect = await approved[1](transaction, request)
                if effect.value.status is ToolOperationStatus.CLAIMED and effect.value.producer_generation != generation:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                if budget is not None and effect.value.status is ToolOperationStatus.CLAIMED:
                    call_identity = canonical_sha256({
                        "execution_id": effect.value.execution_id, "tool_operation_id": effect.value.tool_operation_id,
                        "fence": effect.value.fence,
                    })
                    await budget.admit_tool_in_transaction(
                        transaction.transaction(budget.state_store), admitted_scope, call_identity,
                        admission_id=budget_receipt,
                    )
                receipt = await native.write_prepared_step(transaction.transaction(state_store), prepared)
                return effect, receipt

            async def commit():
                return await group.mutate(participants, write)

            effect, receipt = await commit() if budget is None else await budget.retry_admission(commit)
            native.confirm_prepared_step(receipt)
            return effect

        def require_admitted(observed, *, operation_id, tenant_id, owner, fence):
            value = None if observed is None else observed.value
            if (value is None or tenant_id != self._tenant_id or owner != self._owner
                    or (value.tool_operation_id, value.execution_id, value.agent_run_id, value.producer_generation,
                        value.owner, value.fence) != (operation_id, key.turn_id, self._agent_run_id, generation, owner, fence)):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        async def terminal(operation_id, *, tenant_id, owner, fence, observed, event, result_payload=None,
                           error_code=None, error_payload=None):
            if observed is None:
                # The existing commit readback can invalidate its local receipt.
                observed = await repository.observe_operation(operation_id, tenant_id=tenant_id)
            require_admitted(observed, operation_id=operation_id, tenant_id=tenant_id, owner=owner, fence=fence)
            if event.run_id != self._agent_run_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            prepared = await native.prepare_step(events=(prepare_event(event),))
            if (result_payload is None and (error_code is None or error_payload is None)) or (
                result_payload is not None and (error_code is not None or error_payload is not None)
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "tool_terminal_commit", "reason": "result_and_error_receipts_inconsistent"},
                )

            async def write(transaction):
                # Stop/expiry does not erase a known leaf outcome. Its retained
                # operation owner, generation and fence are the write proof.
                # The event belongs only to that attempt, not the public turn.
                tools = transaction.transaction(repository.state_store)
                if result_payload is not None:
                    effect = await repository.complete_in_transaction(
                        tools, operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                        result_payload=result_payload, observed=observed,
                    )
                else:
                    effect = await repository.fail_in_transaction(
                        tools, operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                        error_code=error_code, error_payload=error_payload, observed=observed,
                    )
                receipt = await native.write_prepared_step(transaction.transaction(state_store), prepared)
                return effect, receipt

            effect, receipt = await group.mutate(members, write)
            native.confirm_prepared_step(receipt)
            return effect, self._cancellation_requested

        async def unknown(operation_id, *, tenant_id, owner, fence, error_code, event):
            observed = next((receipt for receipt in self._effect_receipts.values()
                             if receipt.value.tool_operation_id == operation_id), None)
            if observed is None:
                observed = await repository.observe_operation(operation_id, tenant_id=tenant_id)
            require_admitted(observed, operation_id=operation_id, tenant_id=tenant_id, owner=owner, fence=fence)
            if event.run_id != self._agent_run_id:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            prepared = await native.prepare_step(events=(prepare_event(event),))
            receipt = None

            async def write(transaction):
                nonlocal receipt
                receipt = await native.write_prepared_step(transaction, prepared)

            effect = await repository.mark_effect_unknown(
                operation_id, tenant_id=tenant_id, owner=owner, fence=fence, error_code=error_code, write=write,
            )
            if receipt is not None:
                native.confirm_prepared_step(receipt)
            return effect

        async def defer(operation_id, *, tenant_id, owner, fence):
            observed = next((receipt for receipt in self._effect_receipts.values()
                             if receipt.value.tool_operation_id == operation_id), None)
            if observed is None:
                observed = await repository.observe_operation(operation_id, tenant_id=tenant_id)
            require_admitted(observed, operation_id=operation_id, tenant_id=tenant_id, owner=owner, fence=fence)

            async def write(transaction):
                await guard(transaction.transaction(state_store))
                return await repository.defer_in_transaction(
                    transaction.transaction(repository.state_store), operation_id,
                    tenant_id=tenant_id, owner=owner, fence=fence,
                )

            return await group.mutate(members, write)

        async def pause(value: ToolOperationRecord) -> None:
            async def write(transaction):
                await guard(transaction.transaction(state_store))
                (stored,) = await repository.reserve_many_in_transaction(
                    transaction.transaction(repository.state_store), (value,),
                )
                if (stored.status is not ToolOperationStatus.PENDING or stored.owner is not None
                        or stored.producer_generation != generation):
                    raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)

            await group.mutate(members, write)

        self._canonical_pause = pause
        self._canonical_defer = defer
        self.prepare_boundaries(admission=admit, terminal=terminal, unknown=unknown)
        self._canonical_event_writer = publish_event
        self._canonical_event_projection = prepare_event
        self._producer_generation = generation

    async def _split_admission(
        self, request: ToolOperationAdmission, *, observed: Observed[ToolOperationRecord] | None,
        event: StepEvent, known_new: bool,
    ) -> Observed[ToolOperationRecord]:
        try:
            if self._terminal_commands is not None:
                receipt = await self._terminal_commands.commit_tool_admission(request, observed=observed)
            else:
                value = await self._repository.admit(request)
                receipt = await self._repository.observe_operation(value.tool_operation_id, tenant_id=self._tenant_id)
        except AIError as error:
            if error.code is not ErrorCode.TOOL_EFFECT_UNKNOWN:
                raise
            receipt = await self._repository.observe_operation(request.tool_operation_id, tenant_id=self._tenant_id)
            if receipt is None or receipt.value.status is not ToolOperationStatus.EFFECT_UNKNOWN:
                raise
        if receipt is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "split_tool_admission", "reason": "source_receipt_missing"},
            )
        await self._publish_native_event(event)
        return receipt

    async def _split_terminal(
        self, tool_operation_id: str, *, tenant_id: str, owner: str, fence: int,
        observed: Observed[ToolOperationRecord] | None, event: StepEvent,
        result_payload: StoredPayload | None = None,
        error_code: str | None = None, error_payload: StoredPayload | None = None,
        record_update: RecordUpdate | None = None,
    ) -> tuple[Observed[ToolOperationRecord], bool]:
        if record_update is not None:
            assert self._read_execution is not None and self._terminal_commands is not None
            execution = await self._read_execution()
            if execution is None:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            settled = await self._terminal_commands.commit_tool_terminal_boundary(
                tool_operation_id, tenant_id=tenant_id, owner=owner, fence=fence, observed=observed,
                execution=execution, result_payload=result_payload,
                record_update=record_update if execution.value.producer_generation == self._producer_generation else None,
            )
            receipt, cancelled = settled.operation, False
        elif self._terminal_commands is not None:
            receipt, cancelled = await self._terminal_commands.commit_tool_terminal(
                tool_operation_id, tenant_id=tenant_id, owner=owner, fence=fence, observed=observed,
                result_payload=result_payload, error_code=error_code, error_payload=error_payload,
            )
        else:
            if result_payload is not None:
                await self._repository.complete_payload(tool_operation_id, tenant_id=tenant_id,
                    owner=owner, fence=fence, result_payload=result_payload)
            elif error_code is not None and error_payload is not None:
                await self._repository.fail_payload(tool_operation_id, tenant_id=tenant_id,
                    owner=owner, fence=fence, error_code=error_code, error_payload=error_payload)
            else:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "split_tool_settlement", "reason": "success_receipt_has_error_payload"},
                )
            receipt = await self._repository.observe_operation(tool_operation_id, tenant_id=tenant_id)
            if receipt is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "split_tool_settlement", "reason": "source_receipt_missing"},
                )
            cancelled = False
        await self._publish_native_event(event, fixed_error_source=error_payload is not None)
        native = self._native_step_store
        source = native.backup_source if isinstance(native, SqlStepStore) else None
        if error_payload is not None and source is not None:
            await self._repository.share_published_error(tool_operation_id, tenant_id=tenant_id,
                source=NativeToolErrorReference(source.group_id, source.store_key, event.run_id, event.idempotency_key))
            current = await self._repository.observe_operation(tool_operation_id, tenant_id=tenant_id)
            if current is None or current.value != receipt.value:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "split_tool_settlement", "reason": "source_receipt_readback_mismatch"},
                )
            receipt = current
        return receipt, cancelled

    async def _publish_native_event(
        self, event: StepEvent, *, readback: bool = False, fixed_error_source: bool = False,
    ) -> None:
        store = self._native_step_store
        if store is None:
            return
        key = (event.idempotency_key if self._canonical_event_projection is None
               else self._canonical_event_projection(event).idempotency_key)
        if readback and any(candidate.idempotency_key == key
                            for candidate in await store.list_events(run_id=event.run_id)):
            return
        if self._canonical_event_writer is not None:
            if readback:
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "native_tool_event_publish"})
            await self._canonical_event_writer(event)
        elif fixed_error_source and isinstance(store, SqlStepStore):
            await store.append_event(event, fixed_error_source=True)
        else:
            await store.append_event(event)

    def bind_boundaries(
        self, *, admission: ToolAdmissionBoundary, terminal: ToolTerminalBoundary,
        unknown: ToolUnknownBoundary | None = None,
    ) -> None:
        """Bind this turn's sole admission/result writer before any leaf runs."""
        if self._decisions or self._admission_boundary is not None or self._terminal_boundary is not None:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self._admission_boundary = admission
        self._terminal_boundary = terminal
        self._unknown_boundary = unknown

    def _terminal_event(
        self, decision: ToolOperationDecision, *, failed: bool = False, error: str | None = None,
    ) -> StepEvent:
        started = self._tool_events.get(decision.operation_id)
        if started is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_event", "reason": "terminal_event_missing_start"},
            )
        kind = "tool_call_failed" if failed else "tool_call_completed"
        return replace(
            started, kind=kind, timestamp=datetime.now(UTC), error=error,
            idempotency_key=deterministic_id("tool", decision.operation_id, started.step_index, decision.fence, kind),
        )

    def _unknown_event(self, operation_id: str, fence: int) -> StepEvent:
        started = self._tool_events.get(operation_id)
        if started is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_event", "reason": "unknown_effect_event_missing_start"},
            )
        return replace(started, kind="tool_call_failed", timestamp=datetime.now(UTC),
            error=ErrorCode.TOOL_EFFECT_UNKNOWN.value,
            idempotency_key=deterministic_id("tool", operation_id, started.step_index, fence, "unknown"))

    @property
    def cancellation_requested(self) -> bool:
        return self._cancellation_requested

    async def require_active(self) -> None:
        if self._require_active is not None:
            await self._require_active()

    async def require_fresh_control(self) -> None:
        if self._require_fresh_control is not None:
            await self._require_fresh_control()
        else:
            await self.require_active()

    async def defer_before_effect(
        self, call: ToolCallPart, args: dict[str, Any], *,
        replay_safe: bool, capability_ref: CapabilityRef | None,
    ) -> None:
        """Reserve the canonical leaf without claiming or dispatching an effect."""
        if self._canonical_pause is None:
            return
        call_id = call.tool_call_id
        operation_id = self._operation_id(self._agent_run_id, call_id)
        prior = self._operation_ids.get(call_id)
        if prior is not None and prior != operation_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        await self._canonical_pause(await self._pending_tool_record(
            call, _portable_arguments(args), replay_safe=replay_safe, capability_ref=capability_ref,
        ))
        self._operation_ids[call_id] = operation_id
        self._admission_attempts.add(operation_id)
        if self._operation_observer is not None:
            self._operation_observer(call_id, operation_id)

    async def _pending_tool_record(
        self, call: ToolCallPart, portable_args: dict[str, Any], *, replay_safe: bool,
        capability_ref: CapabilityRef | None,
    ) -> ToolOperationRecord:
        call_id = call.tool_call_id
        operation_id = self._operation_id(self._agent_run_id, call_id)
        now = datetime.now(UTC)
        return ToolOperationRecord(
            tool_operation_id=operation_id, execution_id=self._execution_id, agent_run_id=self._agent_run_id,
            tool_call_id=call_id, tool_name=call.tool_name, arguments_digest=canonical_sha256(portable_args),
            binding_digest=self._binding_digest, replay_safe=replay_safe, status=ToolOperationStatus.PENDING,
            owner=None, fence=0, error_code=None, created_at=now, updated_at=now,
            producer_generation=self._producer_generation, arguments_payload=await self._arguments_payload(portable_args),
            capability_ref=capability_ref,
        )

    async def begin(
        self,
        ctx: PydanticRunContext[None],
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        replay_safe: bool,
        *,
        capability_ref: CapabilityRef | None = None,
    ) -> "ToolOperationDecision | None":
        if (not isinstance(replay_safe, bool)
                or capability_ref is not None and not isinstance(capability_ref, CapabilityRef)):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        record_result = self.records_tool(capability_ref)
        if record_result and (
            self._terminal_commands is None or self._read_execution is None
            or not self._terminal_commands.can_record_tool_results()
        ):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, "Agent recording requires a shared tool settlement store")
        if self._before_effect is not None and (self._pending_tools is None or record_result):
            await self._before_effect()
        key = (self._run_id(ctx), call.tool_call_id)
        portable_args = _portable_arguments(args)
        arguments_digest = canonical_sha256(portable_args)
        fingerprint = (tool_def.name, arguments_digest)
        # A new call can run a verified replay-safe tool; the interrupted call
        # keeps its original receipt and is never re-dispatched here.
        if call.tool_call_id in self._missing_interruptions or any(
            fingerprint == (record.tool_name, record.arguments_digest)
            and not (
                call.tool_call_id != record.tool_call_id
                and replay_safe and record.replay_safe
                and capability_ref is not None and capability_ref == record.capability_ref
            )
            for record in self._reported_interruptions.values()
        ):
            raise ToolCallFailed(_INTERRUPTED_TOOL_MESSAGE)
        prior = self._decisions.get(key)
        if prior is not None:
            if self._decision_fingerprints.get(key) != fingerprint:
                raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
            observed = self._effect_receipts.get(call.tool_call_id)
            receipt = None if observed is None else observed.value
            settled = (prior.has_cached_result or prior.cached_error is not None
                       or receipt is not None and receipt.status in {
                           ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED,
                       })
            original = prior.capability_ref
            requested = capability_ref
            if not settled and not prior.staged and (prior.replay_safe is not replay_safe or original != requested):
                raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
            if receipt is not None and receipt.status is ToolOperationStatus.CLAIMED:
                if self._canonical_event_writer is not None:
                    raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)
                if self._budget_scope_id is not None:
                    raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT, safe_details={
                        "scope_id": self._budget_scope_id,
                        "dimension": "tool_calls", "reason": "duplicate_dispatch",
                    })
                return prior
            if (receipt is not None and receipt.status is not ToolOperationStatus.PENDING
                    and self._admission_boundary is None):
                decision = await self._decision_from_record(receipt, replay_safe)
                self._decisions[key] = decision
                return decision
        arguments_payload = await self._arguments_payload(portable_args)
        observed = self._effect_receipts.get(call.tool_call_id)
        receipt = None if observed is None else observed.value
        replay_agent_run_id = None if receipt is None else receipt.agent_run_id
        operation_id = self._operation_ids.get(call.tool_call_id)
        if receipt is None and operation_id is not None:
            observed = await self._repository.observe_operation(operation_id, tenant_id=self._tenant_id)
            receipt = None if observed is None else observed.value
            if receipt is not None:
                if receipt.execution_id != self._execution_id or receipt.tool_call_id != call.tool_call_id:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                replay_agent_run_id = receipt.agent_run_id
                self._effect_receipts[call.tool_call_id] = observed
        operation_id = (receipt.tool_operation_id if receipt is not None else operation_id
                        or self._operation_id(self._run_id(ctx), call.tool_call_id))
        self._operation_ids[call.tool_call_id] = operation_id
        replay_agent_run_id = replay_agent_run_id or self._run_id(ctx)
        admission = ToolOperationAdmission(
            execution_id=self._execution_id,
            tool_operation_id=operation_id,
            agent_run_id=self._run_id(ctx),
            recovery_agent_run_id=(replay_agent_run_id if replay_agent_run_id != self._run_id(ctx) else None),
            tool_call_id=call.tool_call_id,
            tool_name=tool_def.name,
            arguments_digest=arguments_digest,
            binding_digest=self._binding_digest,
            replay_safe=replay_safe,
            owner=self._owner,
            arguments_payload=arguments_payload,
            producer_generation=self._producer_generation,
            capability_ref=capability_ref,
        )
        event = None
        known_new = (operation_id not in self._admission_attempts
                     and observed is None and prior is None and self._recovery_agent_run_id is None)
        self._admission_attempts.add(operation_id)
        if self._pending_tools is not None and not record_result:
            if self._native_step_store is not None:
                await self._pending_tools.materialize_tool_operations()
            staged = await self._pending_tools.stage_tool_operation(admission)
            if staged is not None:
                if self._operation_observer is not None:
                    self._operation_observer(staged.tool_call_id, staged.tool_operation_id)
                decision = replace(await self._decision_from_record(staged, replay_safe), staged=True)
                self._decisions[key] = decision
                self._decision_fingerprints[key] = fingerprint
                return decision
        if self._admission_boundary is not None:
            event = StepEvent(
                run_id=self._agent_run_id, kind="tool_call_started", step_index=ctx.run_step,
                conversation_id=ctx.conversation_id,
                agent_name=(self._native_run.agent_name if self._native_run is not None
                            else None if ctx.agent is None else ctx.agent.name),
                parent_run_id=None if self._native_run is None else self._native_run.parent_run_id,
                metadata={**({} if self._native_run is None else dict(self._native_run.metadata)),
                          TOOL_OPERATION_ID_METADATA_KEY: operation_id},
                tool_call_id=call.tool_call_id, tool_name=tool_def.name,
                idempotency_key=deterministic_id("tool", operation_id, ctx.run_step, "started"),
            )
            try:
                confirmed = await self._admission_boundary(
                    admission,
                    observed=(observed if observed is not None
                              and observed.value.agent_run_id == self._run_id(ctx) else None),
                    event=event,
                    known_new=known_new,
                )
            except BaseException:
                self._effect_receipts.pop(call.tool_call_id, None)
                raise
            existing = confirmed.value
        elif self._terminal_commands is not None:
            try:
                confirmed = await self._terminal_commands.commit_tool_admission(
                    admission, observed=(observed if observed is not None
                                         and observed.value.agent_run_id == self._run_id(ctx) else None),
                )
            except BaseException:
                self._effect_receipts.pop(call.tool_call_id, None)
                raise
            existing = confirmed.value
        else:
            existing = await self._repository.admit(admission)
            confirmed = await self._repository.observe_operation(existing.tool_operation_id, tenant_id=self._tenant_id)
            if confirmed is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "tool_admission", "reason": "confirmed_claim_receipt_missing"},
                )
        if existing.tool_call_id != call.tool_call_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_admission", "reason": "tool_call_id_mismatch"},
            )
        self._effect_receipts[existing.tool_call_id] = confirmed
        if self._operation_observer is not None:
            self._operation_observer(existing.tool_call_id, existing.tool_operation_id)
        if event is not None:
            self._tool_events[existing.tool_operation_id] = event
        if event is not None and existing.status is ToolOperationStatus.EFFECT_UNKNOWN:
            await self._publish_native_event(self._unknown_event(existing.tool_operation_id, existing.fence))
        decision = await self._decision_from_record(existing, replay_safe)
        if self._admission_boundary is not None and (decision.has_cached_result or decision.cached_error is not None):
            await self._publish_native_event(self._terminal_event(
                decision, failed=decision.cached_error is not None,
                error=None if decision.cached_error is None else decision.cached_error.message,
            ))
        self._decisions[key] = decision
        self._decision_fingerprints[key] = fingerprint
        _logger.debug(
            "tool operation admitted: execution=%s agent_run=%s tool=%s call=%s operation=%s status=%s",
            self._execution_id,
            self._run_id(ctx),
            tool_def.name,
            call.tool_call_id,
            decision.operation_id,
            "cached"
            if decision.has_cached_result or decision.cached_error is not None
            else "claimed",
        )
        return decision

    def bind_operation_observer(self, observer: Callable[[str, str], None]) -> None:
        """Expose confirmed admission identity to this run's trace recorder."""
        self._operation_observer = observer

    def release_turn_working_set(self) -> None:
        """Drop local copies and the run recorder after the Session producer joins."""
        self._operation_observer = None
        self._effect_receipts.clear()
        self._tool_events.clear()
        self._decisions.clear()
        self._reported_interruptions.clear()

    def _operation_id(self, run_id: str, tool_call_id: str) -> str:
        return tool_operation_id(tenant_id=self._tenant_id, execution_id=self._execution_id,
                                 agent_run_id=run_id, tool_call_id=tool_call_id)


    def _effect_source_run(self, run_id: str) -> str:
        if run_id not in {self._agent_run_id, self._recovery_agent_run_id}:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        return self._recovery_agent_run_id or run_id

    async def record_tool_effect(self, record: ToolEffectRecord) -> None:
        source_run_id = self._effect_source_run(record.run_id)
        observed = self._effect_receipts.get(record.tool_call_id)
        receipt = None if observed is None else observed.value
        if self._admission_boundary is not None:
            if receipt is None or record.status != receipt.to_tool_effect(record.run_id).status:
                raise RuntimeError("tool effect lifecycle belongs to the admitted leaf boundary")
        if receipt is not None and receipt.status in {
            ToolOperationStatus.CLAIMED, ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED,
        }:
            if receipt.tool_name != record.tool_name:
                raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
            if (
                receipt.effect_started_at is not None
                and record.idempotency_key in {None, receipt.effect_idempotency_key}
                and record.effect_summary in {None, receipt.effect_summary}
            ):
                return
        operation = await self._repository.record_tool_effect(
            record,
            execution_id=self._execution_id,
            tool_operation_id=(receipt.tool_operation_id if receipt is not None
                               else self._operation_ids.get(record.tool_call_id)
                               or self._operation_id(record.run_id, record.tool_call_id)),
            binding_digest=self._binding_digest,
            recovery_agent_run_id=(receipt.agent_run_id if receipt is not None and receipt.agent_run_id != record.run_id
                                   else source_run_id if source_run_id != record.run_id else None),
            observed=observed,
        )
        self._effect_receipts[record.tool_call_id] = operation

    async def get_tool_effect(
        self, *, run_id: str, tool_call_id: str,
    ) -> ToolEffectRecord | None:
        source_run_id = self._effect_source_run(run_id)
        staged = None if self._pending_tools is None else self._pending_tools.pending_tool_operations()
        if staged is not None:
            operation = next((value for value in staged if value.tool_call_id == tool_call_id
                              and (run_id == self._agent_run_id or value.agent_run_id == run_id)), None)
            return None if operation is None else operation.to_tool_effect(run_id)
        observed = self._effect_receipts.get(tool_call_id)
        receipt = None if observed is None else observed.value
        if (
            receipt is not None
            and receipt.status is not ToolOperationStatus.EFFECT_UNKNOWN
            and run_id == self._agent_run_id
        ):
            return receipt.to_tool_effect(run_id)
        identity = self._operation_ids.get(tool_call_id)
        if identity is None:
            identity = self._operation_id(run_id, tool_call_id)
        receipt = await self._repository.get_operation(identity, tenant_id=self._tenant_id)
        if receipt is not None and (receipt.execution_id != self._execution_id or receipt.tool_call_id != tool_call_id):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if receipt is not None and run_id != self._agent_run_id and receipt.agent_run_id != run_id:
            return None
        return None if receipt is None else receipt.to_tool_effect(run_id)

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        source_run_id = self._effect_source_run(run_id)
        staged = None if self._pending_tools is None else self._pending_tools.pending_tool_operations()
        if staged is not None:
            return [effect for value in staged
                    if (run_id == self._agent_run_id or value.agent_run_id == run_id)
                    and (effect := value.to_tool_effect(run_id)).status == "started"]
        values = await self._repository.get_operations(tuple(self._operation_ids.values()), tenant_id=self._tenant_id)
        if any(value.execution_id != self._execution_id for value in values):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        return [effect for value in values
                if (run_id == self._agent_run_id or value.agent_run_id == run_id)
                and (effect := value.to_tool_effect(run_id)).status == "started"]

    async def existing_call_ids(self, tool_call_ids: Sequence[str]) -> frozenset[str]:
        staged = None if self._pending_tools is None else self._pending_tools.pending_tool_operations()
        if staged is not None:
            return frozenset(value.tool_call_id for value in staged if value.tool_call_id in tool_call_ids)
        known = frozenset(call_id for call_id in tool_call_ids if call_id in self._effect_receipts)
        missing = tuple(call_id for call_id in tool_call_ids if call_id not in known)
        if self._fresh_execution and self._recovery_agent_run_id is None:
            missing = tuple(call_id for call_id in missing
                            if self._operation_id(self._agent_run_id, call_id) in self._admission_attempts)
        if not missing:
            return known
        identities = tuple(self._operation_ids.get(call_id) or self._operation_id(self._agent_run_id, call_id)
                           for call_id in missing)
        values = await self._repository.get_operations(identities, tenant_id=self._tenant_id)
        if any(value.execution_id != self._execution_id for value in values):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        known |= frozenset(value.tool_call_id for value in values)
        return known

    def confirmed_terminal_operations(
        self, *, execution: "ExecutionRecord | None" = None,
    ) -> tuple[ToolOperationRecord, ...] | None:
        """Return the complete fresh turn's immutable outcomes, or require a source read."""
        if not self._fresh_execution or self._recovery_agent_run_id is not None:
            return None
        if execution is not None and (
            execution.execution_id != self._execution_id
            or execution.producer_generation != self._producer_generation
            or execution.producer_claim_id != self._owner
            or execution.agent_run_seq != 1
            or execution.recovery is None
            or execution.recovery.agent_run_id != self._agent_run_id
        ):
            return None
        operations = tuple(receipt.value for receipt in self._effect_receipts.values())
        if ({record.tool_operation_id for record in operations} != self._admission_attempts
                or any(record.status not in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}
                       for record in operations)):
            return None
        return operations

    async def list_operations(self) -> tuple[ToolOperationRecord, ...]:
        staged = None if self._pending_tools is None else self._pending_tools.pending_tool_operations()
        if staged is not None:
            return staged
        confirmed = self.confirmed_terminal_operations()
        if confirmed is not None:
            return confirmed
        values = await self._repository.get_operations(tuple(self._operation_ids.values()), tenant_id=self._tenant_id)
        if any(value.execution_id != self._execution_id for value in values):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        return values

    async def resume_canonical_approval(self, pending: "PendingDeferredCall", *, generation: int) -> None:
        """Seed only the original, still-pending receipt for an approved canonical leaf."""
        operation_id = self._operation_id(self._agent_run_id, pending.tool_call_id)
        if (self._canonical_event_writer is None or self._producer_generation != generation + 1
                or pending.operation_id != operation_id):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        observed = await self._repository.observe_operation(operation_id, tenant_id=self._tenant_id)
        value = None if observed is None else observed.value
        if (value is None or value.status is not ToolOperationStatus.PENDING or value.owner is not None
                or (value.execution_id, value.agent_run_id, value.binding_digest, value.producer_generation,
                    value.tool_call_id, value.tool_name, value.capability_ref, value.arguments_payload)
                != (self._execution_id, self._agent_run_id, self._binding_digest, generation,
                    pending.tool_call_id, pending.tool_name, pending.capability_ref, pending.arguments_payload)):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"recovery_stage": "approval", "reason": "approved_tool_receipt_unconfirmed"},
            )
        self._operation_ids[pending.tool_call_id] = operation_id
        self._effect_receipts[pending.tool_call_id] = observed

    def reported_interruption(self, record: ToolOperationRecord) -> bool:
        """Whether this recovery already showed the model this unresolved receipt."""
        return self._reported_interruptions.get(record.tool_operation_id) == record

    def _interruption_marker(self, call_id: str, record: ToolOperationRecord | None = None) -> list[JsonValue]:
        if record is None:
            return [self._operation_id(self._agent_run_id, call_id), None, None]
        return [record.tool_operation_id, record.producer_generation, record.fence]

    def checkpoint_interruptions(self, messages: Iterable[ModelMessage]) -> Iterator[ModelMessage]:
        """Tag the SDK's supplied failure in the already-owned checkpoint suffix."""
        if not self._reported_interruptions and not self._missing_interruptions:
            yield from messages
            return
        markers = {
            record.tool_call_id: (record.tool_name, self._interruption_marker(record.tool_call_id, record))
            for record in self._reported_interruptions.values()
        }
        markers.update({
            call_id: (tool_name, self._interruption_marker(call_id))
            for call_id, tool_name in self._missing_interruptions.items()
        })
        for message in messages:
            if isinstance(message, ModelRequest):
                parts = []
                for part in message.parts:
                    interrupted = markers.get(part.tool_call_id) if isinstance(part, ToolReturnPart) else None
                    if interrupted is not None and part.tool_name == interrupted[0] and part.outcome == "failed":
                        metadata = dict(part.metadata) if isinstance(part.metadata, Mapping) else {}
                        part = replace(part, metadata={**metadata, _INTERRUPTED_TOOL_RECEIPT: interrupted[1]})
                    parts.append(part)
                message = replace(message, parts=parts)
            yield message

    def has_checkpoint_interruption(self, part: ToolReturnPart) -> bool:
        if part.outcome != "failed" or not isinstance(part.metadata, Mapping):
            return False
        marker = part.metadata.get(_INTERRUPTED_TOOL_RECEIPT)
        if self._missing_interruptions.get(part.tool_call_id) == part.tool_name:
            return marker == self._interruption_marker(part.tool_call_id)
        identity = self._operation_ids.get(part.tool_call_id)
        record = None if identity is None else self._reported_interruptions.get(identity)
        return (record is not None and part.tool_name == record.tool_name
                and marker == self._interruption_marker(record.tool_call_id, record))

    async def resume_canonical_effects(
        self,
        pending_calls: Mapping[str, str],
        *,
        interrupted_generation: int | None = None,
        retained_returns: Sequence[ToolReturnPart] = (),
        checkpoint_completed_calls: Mapping[str, str] | None = None,
        delegate_names: frozenset[str] = frozenset({"delegate_task"}),
        recover_delegate: Callable[
            [ToolOperationRecord, Mapping[str, JsonValue]], Awaitable[ToolOperationRecord],
        ] | None = None,
        controlled_delegate_stop: bool = False,
    ):
        """Project retained outcomes and explicitly reported interruptions; never replay a leaf."""
        from pydantic_ai.tools import DeferredToolResults

        if self._canonical_event_writer is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        values = await self._repository.list_by_agent_run(
            self._agent_run_id, tenant_id=self._tenant_id, execution_id=self._execution_id,
        )
        retained = {
            part.tool_call_id: part for part in retained_returns
            if part.outcome == "failed" and isinstance(part.metadata, Mapping)
            and _INTERRUPTED_TOOL_RECEIPT in part.metadata
        }
        receipts = {}
        pending_recovery = []
        for value in values:
            if (value.execution_id != self._execution_id or value.agent_run_id != self._agent_run_id
                    or value.tool_call_id in receipts):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"recovery_stage": "tool_receipts", "reason": "invalid_tool_receipt_identity"},
                )
            if value.tool_call_id in pending_calls and pending_calls[value.tool_call_id] != value.tool_name:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"recovery_stage": "tool_receipts", "reason": "pending_tool_receipt_name_mismatch"},
                )
            if checkpoint_completed_calls and value.tool_call_id in checkpoint_completed_calls:
                tool_name = checkpoint_completed_calls[value.tool_call_id]
                if (value.status is not ToolOperationStatus.COMPLETED
                        or value.tool_name != tool_name or value.binding_digest != self._binding_digest
                        or value.tool_operation_id != self._operation_id(self._agent_run_id, value.tool_call_id)
                        or value.producer_generation is None or interrupted_generation is None
                        or not 1 <= value.producer_generation <= interrupted_generation):
                    return None
            if value.status not in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}:
                if (value.binding_digest != self._binding_digest
                        or value.status not in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}):
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"recovery_stage": "tool_receipts", "reason": "tool_receipt_status_or_binding_mismatch"},
                    )
                if value.tool_name in delegate_names:
                    if (recover_delegate is None or value.replay_safe
                            or pending_calls.get(value.tool_call_id) != value.tool_name):
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"recovery_stage": "tool_receipts", "reason": "delegate_recovery_unavailable"},
                        )
                    pending_recovery.append(value)
                else:
                    if (interrupted_generation is None or self._producer_generation != interrupted_generation + 1
                            or value.tool_operation_id != self._operation_id(self._agent_run_id, value.tool_call_id)):
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"recovery_stage": "tool_receipts", "reason": "tool_recovery_identity_mismatch"},
                        )
                    part = retained.get(value.tool_call_id)
                    if (part is not None and part.tool_name == value.tool_name
                            and part.metadata[_INTERRUPTED_TOOL_RECEIPT] == self._interruption_marker(value.tool_call_id, value)
                            and value.producer_generation is not None
                            and value.producer_generation < interrupted_generation
                            and value.tool_call_id not in pending_calls):
                        self._operation_ids[value.tool_call_id] = value.tool_operation_id
                        self._reported_interruptions[value.tool_operation_id] = value
                    elif (value.producer_generation != interrupted_generation
                          or pending_calls.get(value.tool_call_id) != value.tool_name):
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"recovery_stage": "tool_receipts", "reason": "tool_receipt_generation_or_frontier_mismatch"},
                        )
            receipts[value.tool_call_id] = value
        results = DeferredToolResults()
        missing = {call_id: name for call_id, name in pending_calls.items() if call_id not in receipts}
        if not delegate_names.isdisjoint(missing.values()):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"recovery_stage": "tool_receipts", "reason": "pending_delegate_receipt_missing"},
            )
        # A checkpoint call without an operation cannot prove either success or
        # dispatch. Supply an interruption, never a new reservation or replay.
        self._missing_interruptions.update({
            call_id: part.tool_name for call_id, part in retained.items()
            if call_id not in receipts and call_id not in pending_calls and part.tool_name not in delegate_names
            and part.metadata[_INTERRUPTED_TOOL_RECEIPT] == self._interruption_marker(call_id)
        })
        self._missing_interruptions.update(missing)
        for value in pending_recovery:
            assert recover_delegate is not None
            invalid_arguments = {"recovery_stage": "tool_receipts", "reason": "delegate_receipt_arguments_invalid"}
            if value.arguments_payload is None:
                raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details=invalid_arguments)
            payload = await self._payload_bytes(value.arguments_payload)
            try:
                args = normalize_json_value(json.loads(payload))
            except ValueError as error:
                raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details=invalid_arguments) from error
            if not isinstance(args, dict) or canonical_sha256(args) != value.arguments_digest:
                raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details=invalid_arguments)
            terminal = await recover_delegate(value, args)
            if ((terminal.tool_operation_id, terminal.execution_id, terminal.agent_run_id, terminal.tool_call_id,
                 terminal.tool_name, terminal.binding_digest, terminal.arguments_digest)
                    != (value.tool_operation_id, value.execution_id, value.agent_run_id, value.tool_call_id,
                        value.tool_name, value.binding_digest, value.arguments_digest)
                    or terminal.status not in {ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED}):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"recovery_stage": "tool_receipts", "reason": "delegate_terminal_receipt_mismatch"},
                )
            receipts[value.tool_call_id] = terminal
        for call_id in pending_calls:
            if call_id in missing:
                results.calls[call_id] = PydanticToolControlCapability.build_tool_failed(_INTERRUPTED_TOOL_MESSAGE)
                continue
            value = receipts[call_id]
            self._operation_ids[call_id] = value.tool_operation_id
            if value.status in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}:
                self._reported_interruptions[value.tool_operation_id] = value
                results.calls[call_id] = PydanticToolControlCapability.build_tool_failed(_INTERRUPTED_TOOL_MESSAGE)
            else:
                results.calls[call_id] = await self._canonical_effect_result(value)
        # Preserve proved terminal receipts, but an unsealed process-loss
        # frontier does not authorize an SDK continuation of a withdrawn call.
        if not controlled_delegate_stop and not delegate_names.isdisjoint(pending_calls.values()):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"recovery_stage": "tool_receipts", "reason": "delegate_parent_checkpoint_incomplete"},
            )
        if checkpoint_completed_calls and not checkpoint_completed_calls.keys() <= receipts.keys():
            return None
        return results if pending_calls or checkpoint_completed_calls else None

    async def native_delegate_payload(
        self, original: ToolOperationRecord, child: "ExecutionRecord", result: dict[str, JsonValue] | ToolCallFailed,
    ) -> tuple[StoredPayload | None, str | None, StoredPayload | None]:
        if isinstance(result, ToolCallFailed):
            code, payload = _encode_tool_failure(result)
            return None, code, payload
        if child.completed_at is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "subagent_tool_result", "reason": "child_completion_timestamp_missing"},
            )
        message = ModelRequest(parts=[
            ToolReturnPart(
                "runtime", result,
                tool_call_id=original.tool_operation_id, timestamp=child.completed_at,
            ),
        ], timestamp=child.completed_at)
        return await self._payload(encode_model_messages((message,))), None, None

    async def _canonical_effect_result(self, value: ToolOperationRecord):
        if value.execution_id != self._execution_id or value.agent_run_id != self._agent_run_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if value.status is ToolOperationStatus.COMPLETED:
            return await self._decode_result(value)
        if value.status is not ToolOperationStatus.FAILED:
            raise AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={"phase": "tool_receipt_replay", "reason": "terminal_result_unavailable"},
            )
        error = await self._decode_error(value)
        if isinstance(error, ToolCallRetry):
            return PydanticToolControlCapability.build_model_retry(error.message)
        return PydanticToolControlCapability.build_tool_failed(error.content)

    async def _decision_from_record(
        self,
        existing: ToolOperationRecord,
        replay_safe: bool,
    ) -> "ToolOperationDecision":
        if (existing.execution_id != self._execution_id
                or existing.replay_safe is not replay_safe and existing.status not in {
                    ToolOperationStatus.COMPLETED, ToolOperationStatus.FAILED,
                }):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_claim", "reason": "execution_owner_or_replay_policy_mismatch"},
            )
        replay_safe = existing.replay_safe
        if existing.status is ToolOperationStatus.COMPLETED:
            if existing.result_payload is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "tool_claim", "reason": "completed_result_payload_missing"},
                )
            return ToolOperationDecision(
                existing.tool_operation_id,
                self._owner,
                existing.fence,
                replay_safe,
                cached_result=await self._decode_result(existing),
                has_cached_result=True,
                capability_ref=existing.capability_ref,
            )
        if existing.status is ToolOperationStatus.FAILED:
            return ToolOperationDecision(
                existing.tool_operation_id,
                self._owner,
                existing.fence,
                replay_safe,
                cached_error=await self._decode_error(existing),
                capability_ref=existing.capability_ref,
            )
        if existing.status is ToolOperationStatus.EFFECT_UNKNOWN:
            raise AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={"phase": "tool_claim", "reason": "receipt_marked_effect_unknown"},
            )
        if existing.status is not ToolOperationStatus.CLAIMED or existing.owner != self._owner:
            raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)
        return ToolOperationDecision(
            existing.tool_operation_id, self._owner, existing.fence, replay_safe,
            budget_admitted=self._budget_scope_id is not None,
            capability_ref=existing.capability_ref,
        )

    async def complete(self, decision: ToolOperationDecision, result: Any) -> bool:
        # Once a leaf returned, its exact value belongs to settlement even when
        # cancellation arrives while its object payload is being written.
        task = asyncio.create_task(self._complete_result(decision, result))
        settled, error, cancelled = await await_owned_task(task, self._background_tasks)
        if error is not None:
            raise error
        if settled is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_completion", "reason": "terminal_receipt_missing"},
            )
        return settled or cancelled

    async def _complete_result(
        self,
        decision: "ToolOperationDecision",
        result: Any,
    ) -> bool:
        try:
            payload = await self._result_payload(decision, result)
        except BaseException as error:
            _logger.error(
                "tool result encoding failed after execution: execution=%s operation=%s",
                self._execution_id,
                decision.operation_id,
            )
            await self.unknown(decision, error)
            raise

        if (decision.staged and self._pending_tools is not None
                and await self._pending_tools.settle_tool_operation(
                    decision.operation_id, owner=decision.owner, fence=decision.fence,
                    status=ToolOperationStatus.COMPLETED, result_payload=payload,
                )):
            return False

        record_update: RecordUpdate | None = None
        if decision.record_result and self.records_tool(decision.capability_ref):
            assert self._recording is not None and decision.capability_ref is not None
            fact = result.return_value if isinstance(result, ToolReturn) else result
            record_update = self._recording.prepare_update(decision.capability_ref.id, fact)

        async def finish() -> Observed[ToolOperationRecord]:
            if self._terminal_boundary is not None:
                record, cancellation_requested = await self._terminal_boundary(
                    decision.operation_id, tenant_id=self._tenant_id, owner=self._owner, fence=decision.fence,
                    observed=next((receipt for receipt in self._effect_receipts.values()
                                   if receipt.value.tool_operation_id == decision.operation_id), None),
                    event=self._terminal_event(decision), result_payload=payload,
                    **({} if record_update is None else {"record_update": record_update}),
                )
                self._cancellation_requested |= cancellation_requested
                return record
            if record_update is not None:
                assert self._read_execution is not None and self._terminal_commands is not None
                execution = await self._read_execution()
                if execution is None:
                    raise AIError(ErrorCode.STORAGE_NOT_FOUND)
                receipt = await self._terminal_commands.commit_tool_terminal_boundary(
                    decision.operation_id, tenant_id=self._tenant_id, owner=self._owner, fence=decision.fence,
                    execution=execution, result_payload=payload,
                    record_update=record_update if execution.value.producer_generation == self._producer_generation else None,
                )
                return receipt.operation
            if self._terminal_commands is not None:
                record, cancellation_requested = await self._terminal_commands.commit_tool_terminal(
                    decision.operation_id,
                    tenant_id=self._tenant_id,
                    owner=self._owner,
                    fence=decision.fence,
                    observed=next((receipt for receipt in self._effect_receipts.values()
                                   if receipt.value.tool_operation_id == decision.operation_id), None),
                    result_payload=payload,
                )
                self._cancellation_requested |= cancellation_requested
                return record
            await self._repository.complete_payload(
                decision.operation_id,
                tenant_id=self._tenant_id,
                owner=self._owner,
                fence=decision.fence,
                result_payload=payload,
            )
            observed = await self._repository.observe_operation(decision.operation_id, tenant_id=self._tenant_id)
            if observed is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "tool_completion", "reason": "completion_readback_missing"},
                )
            return observed

        return await self._finish_with_readback(
            finish,
            decision,
            expected_status=ToolOperationStatus.COMPLETED,
            expected_payload=payload,
            refresh_execution=record_update is not None,
        )

    async def fail(
        self,
        decision: "ToolOperationDecision",
        error: ToolCallRetry | ToolCallFailed,
    ) -> bool:
        code, payload = await self._error_payload(error)
        if (decision.staged and self._pending_tools is not None
                and await self._pending_tools.settle_tool_operation(
                    decision.operation_id, owner=decision.owner, fence=decision.fence,
                    status=ToolOperationStatus.FAILED, error_code=code, error_payload=payload,
                )):
            return False

        async def finish() -> Observed[ToolOperationRecord]:
            if self._terminal_boundary is not None:
                record, cancellation_requested = await self._terminal_boundary(
                    decision.operation_id, tenant_id=self._tenant_id, owner=self._owner, fence=decision.fence,
                    observed=next((receipt for receipt in self._effect_receipts.values()
                                   if receipt.value.tool_operation_id == decision.operation_id), None),
                    event=self._terminal_event(decision, failed=True, error=error.message),
                    error_code=code, error_payload=payload,
                )
                self._cancellation_requested |= cancellation_requested
                return record
            if self._terminal_commands is not None:
                record, cancellation_requested = await self._terminal_commands.commit_tool_terminal(
                    decision.operation_id,
                    tenant_id=self._tenant_id,
                    owner=self._owner,
                    fence=decision.fence,
                    observed=next((receipt for receipt in self._effect_receipts.values()
                                   if receipt.value.tool_operation_id == decision.operation_id), None),
                    error_code=code,
                    error_payload=payload,
                )
                self._cancellation_requested |= cancellation_requested
                return record
            await self._repository.fail_payload(
                decision.operation_id,
                tenant_id=self._tenant_id,
                owner=self._owner,
                fence=decision.fence,
                error_code=code,
                error_payload=payload,
            )
            observed = await self._repository.observe_operation(decision.operation_id, tenant_id=self._tenant_id)
            if observed is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "tool_failure", "reason": "failure_readback_missing"},
                )
            return observed

        cancelled = await self._finish_with_readback(
            finish,
            decision,
            expected_status=ToolOperationStatus.FAILED,
            expected_payload=payload,
            expected_error=code,
        )
        _logger.debug(
            "tool operation failed: execution=%s operation=%s code=%s signal=%s",
            self._execution_id,
            decision.operation_id,
            code,
            type(error).__name__,
        )
        return cancelled

    async def unknown(
        self,
        decision: "ToolOperationDecision",
        error: BaseException,
    ) -> None:
        code = ErrorCode.TOOL_EFFECT_UNKNOWN.value
        if decision.staged and self._pending_tools is not None:
            await self._pending_tools.settle_tool_operation(
                decision.operation_id, owner=decision.owner, fence=decision.fence,
                status=ToolOperationStatus.EFFECT_UNKNOWN, error_code=code,
            )
            await self._pending_tools.materialize_tool_operations()

        event = (self._unknown_event(decision.operation_id, decision.fence)
                 if self._admission_boundary is not None else None)

        async def finish() -> ToolOperationRecord:
            if self._unknown_boundary is not None and event is not None:
                try:
                    return await self._unknown_boundary(
                        decision.operation_id, tenant_id=self._tenant_id, owner=decision.owner,
                        fence=decision.fence, error_code=code, event=event,
                    )
                except BaseException:
                    if self._canonical_event_writer is not None:
                        raise
                    # Native storage failure must not erase already established
                    # uncertainty. Keep the effect fact, then repair its event.
                    await self._repository.mark_effect_unknown(
                        decision.operation_id, tenant_id=self._tenant_id, owner=decision.owner,
                        fence=decision.fence, error_code=code,
                    )
                    raise
            record = await self._repository.mark_effect_unknown(
                decision.operation_id, tenant_id=self._tenant_id, owner=decision.owner,
                fence=decision.fence, error_code=code,
            )
            if event is not None:
                await self._publish_native_event(event)
            return record

        async def readback() -> CommitObservation[ToolOperationRecord]:
            observed = await self._repository.get_operation(
                decision.operation_id,
                tenant_id=self._tenant_id,
            )
            if observed is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if observed.execution_id != self._execution_id:
                return CommitObservation(
                    DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                    error=AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details={"phase": "tool_effect_readback", "reason": "execution_owner_mismatch"}),
                )
            if observed.status is ToolOperationStatus.EFFECT_UNKNOWN:
                if (
                    observed.owner != decision.owner
                    or observed.fence != decision.fence
                    or observed.error_code != code
                ):
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                    )
                if event is not None:
                    store = self._native_step_store
                    key = (event.idempotency_key if self._canonical_event_projection is None
                           else self._canonical_event_projection(event).idempotency_key)
                    present = (store is not None and any(candidate.idempotency_key == key
                               for candidate in await store.list_events(run_id=event.run_id)))
                    if not present:
                        if self._unknown_boundary is not None:
                            await self._unknown_boundary(
                                decision.operation_id, tenant_id=self._tenant_id, owner=decision.owner,
                                fence=decision.fence, error_code=code, event=event,
                            )
                        else:
                            await self._publish_native_event(event)
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=observed,
                )
            if observed.status is ToolOperationStatus.CLAIMED:
                if (
                    observed.owner == decision.owner
                    and observed.fence == decision.fence
                ):
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                return CommitObservation(
                    DurableCommitState.NOT_COMMITTED,
                    error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                )
            return CommitObservation(
                DurableCommitState.NOT_COMMITTED,
                error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
            )

        result = await run_durable_commit(
            finish,
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED:
            if result.value is not None:
                self._effect_receipts.pop(result.value.tool_call_id, None)
            _logger.error(
                "tool operation effect became unknown: execution=%s operation=%s error=%s",
                self._execution_id,
                decision.operation_id,
                type(error).__name__,
            )
            if result.cancelled:
                raise asyncio.CancelledError
            raise AIError(
                ErrorCode.TOOL_EFFECT_UNKNOWN,
                safe_details={
                    "execution_id": self._execution_id,
                    "operation_id": decision.operation_id,
                    "phase": "tool_effect",
                    "reason": "tool_started_without_confirmed_outcome",
                    "exception_type": type(error).__name__,
                },
            ) from error
        if result.state is DurableCommitState.NOT_COMMITTED:
            if result.error is not None:
                raise result.error
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={
                    "execution_id": self._execution_id,
                    "operation_id": decision.operation_id,
                    "phase": "tool_effect_commit",
                },
            ) from error
        if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_effect_settlement", "reason": "partial_durable_commit"},
            ) from result.error
        if (
            isinstance(result.error, AIError)
            and result.error.code is ErrorCode.TOOL_OPERATION_CONFLICT
        ):
            raise result.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_effect_record"}) from result.error

    async def defer(self, decision: "ToolOperationDecision") -> bool:
        if (decision.staged and self._pending_tools is not None
                and await self._pending_tools.settle_tool_operation(
                    decision.operation_id, owner=decision.owner, fence=decision.fence,
                    status=ToolOperationStatus.PENDING,
                )):
            return False
        async def finish() -> ToolOperationRecord:
            if self._canonical_defer is not None:
                return await self._canonical_defer(
                    decision.operation_id, tenant_id=self._tenant_id, owner=decision.owner, fence=decision.fence,
                )
            if self._terminal_commands is not None:
                return await self._terminal_commands.commit_tool_deferred(
                    decision.operation_id,
                    tenant_id=self._tenant_id,
                    owner=decision.owner,
                    fence=decision.fence,
                )
            return await self._repository.defer(
                decision.operation_id,
                tenant_id=self._tenant_id,
                owner=decision.owner,
                fence=decision.fence,
            )

        async def readback() -> CommitObservation[ToolOperationRecord]:
            observed = await self._repository.get_operation(
                decision.operation_id,
                tenant_id=self._tenant_id,
            )
            if observed is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if observed.execution_id != self._execution_id:
                return CommitObservation(
                    DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                    error=AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details={"phase": "tool_pending_readback", "reason": "execution_owner_mismatch"}),
                )
            if observed.status is ToolOperationStatus.PENDING:
                if (
                    observed.owner is not None
                    or observed.fence != decision.fence
                ):
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details={"phase": "tool_pending_readback", "reason": "pending_receipt_owner_or_fence_mismatch"}),
                    )
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=observed,
                )
            if observed.status is ToolOperationStatus.CLAIMED:
                if (
                    observed.owner == decision.owner
                    and observed.fence == decision.fence
                ):
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                return CommitObservation(
                    DurableCommitState.NOT_COMMITTED,
                    error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                )
            return CommitObservation(
                DurableCommitState.NOT_COMMITTED,
                error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
            )

        result = await run_durable_commit(
            finish,
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED:
            if result.value is not None:
                self._effect_receipts.pop(result.value.tool_call_id, None)
            _logger.debug(
                "tool operation deferred: execution=%s operation=%s",
                self._execution_id,
                decision.operation_id,
            )
            return result.cancelled
        if result.state is DurableCommitState.NOT_COMMITTED:
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                "tool deferred commit left partial durable state",
            ) from result.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_deferred_record"}) from result.error

    async def _result_payload(
        self,
        decision: "ToolOperationDecision",
        result: Any,
    ) -> StoredPayload:
        message = ModelRequest(
            parts=[
                ToolReturnPart("runtime", result, tool_call_id=decision.operation_id)
            ],
        )
        data = encode_model_messages((message,))
        return await self._payload(data)

    async def _decode_result(self, record: ToolOperationRecord) -> Any:
        payload = record.result_payload
        if payload is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_result", "reason": "result_payload_missing"},
            )
        messages = decode_model_messages(await self._payload_bytes(payload))
        if (
            len(messages) != 1
            or not isinstance(messages[0], ModelRequest)
            or len(messages[0].parts) != 1
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_result", "reason": "result_message_envelope_invalid"},
            )
        part = messages[0].parts[0]
        if (
            not isinstance(part, ToolReturnPart)
            or part.tool_call_id != record.tool_operation_id
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_result", "reason": "result_part_or_operation_id_mismatch"},
            )
        return part.content

    async def _decode_error(
        self,
        record: ToolOperationRecord,
    ) -> ToolCallRetry | ToolCallFailed:
        message, details = decode_tool_operation_failure_receipt(record.error_code, record.error_payload)
        if record.error_code == ErrorCode.TOOL_RETRY_REQUIRED.value:
            return ToolCallRetry(message)
        return ToolCallFailed(message, details=details)

    async def _error_payload(
        self,
        error: ToolCallRetry | ToolCallFailed,
    ) -> tuple[str, StoredPayload]:
        return _encode_tool_failure(error)

    async def _finish_with_readback(
        self,
        operation: Callable[[], Awaitable[Observed[ToolOperationRecord]]],
        decision: "ToolOperationDecision",
        *,
        expected_status: ToolOperationStatus,
        expected_payload: StoredPayload,
        expected_error: "str | None" = None,
        refresh_execution: bool = False,
    ) -> bool:
        async def readback() -> CommitObservation[Observed[ToolOperationRecord]]:
            for call_id, prior in tuple(self._effect_receipts.items()):
                if prior.value.tool_operation_id == decision.operation_id:
                    self._effect_receipts.pop(call_id, None)
            receipt = await self._repository.observe_operation(
                decision.operation_id,
                tenant_id=self._tenant_id,
            )
            observed = None if receipt is None else receipt.value
            if observed is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            if observed.status is expected_status:
                if observed.owner != decision.owner or observed.fence != decision.fence:
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                    )
                try:
                    self._verify_terminal_payload(
                        observed,
                        expected_status=expected_status,
                        expected_payload=expected_payload,
                        expected_error=expected_error,
                    )
                except AIError as error:
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=error,
                    )
                if self._admission_boundary is not None:
                    await self._publish_native_event(self._terminal_event(
                        decision, failed=expected_status is ToolOperationStatus.FAILED,
                        error=(None if expected_status is ToolOperationStatus.COMPLETED else
                               decode_tool_operation_failure(observed.error_code, observed.error_payload)),
                    ), readback=True, fixed_error_source=expected_status is ToolOperationStatus.FAILED)
                if refresh_execution:
                    assert self._read_execution is not None
                    if await self._read_execution() is None:
                        return CommitObservation(DurableCommitState.UNRESOLVED)
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=receipt,
                )
            if observed.status in {ToolOperationStatus.CLAIMED, ToolOperationStatus.EFFECT_UNKNOWN}:
                if observed.owner != decision.owner or observed.fence != decision.fence:
                    return CommitObservation(
                        DurableCommitState.NOT_COMMITTED,
                        error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
                    )
                if observed.status is ToolOperationStatus.CLAIMED:
                    return CommitObservation(DurableCommitState.NOT_COMMITTED)
                return CommitObservation(
                    DurableCommitState.NOT_COMMITTED,
                    error=AIError(
                        ErrorCode.TOOL_EFFECT_UNKNOWN,
                        safe_details={"phase": "tool_terminal_readback", "reason": "receipt_marked_effect_unknown",
                                      "operation_id": decision.operation_id},
                    ),
                )
            return CommitObservation(
                DurableCommitState.NOT_COMMITTED,
                error=AIError(ErrorCode.TOOL_OPERATION_CONFLICT),
            )

        result = await run_durable_commit(
            operation,
            readback,
            background_tasks=self._background_tasks,
        )
        if result.state is DurableCommitState.COMMITTED:
            if result.value is not None:
                self._effect_receipts[result.value.value.tool_call_id] = result.value
            return result.cancelled
        if result.state is DurableCommitState.NOT_COMMITTED:
            if result.error is not None:
                raise result.error
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if result.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                "tool terminal commit left partial durable state",
            ) from result.error
        if isinstance(result.error, AIError) and result.error.code in {
            ErrorCode.TOOL_OPERATION_CONFLICT,
            ErrorCode.TOOL_RESULT_CONFLICT,
            ErrorCode.TOOL_EFFECT_UNKNOWN,
        }:
            raise result.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "tool_terminal_readback"}) from result.error

    @staticmethod
    def _verify_terminal_payload(
        record: ToolOperationRecord,
        *,
        expected_status: ToolOperationStatus,
        expected_payload: StoredPayload,
        expected_error: "str | None" = None,
    ) -> None:
        if (
            expected_status is ToolOperationStatus.COMPLETED
            and record.result_payload != expected_payload
        ):
            raise AIError(ErrorCode.TOOL_RESULT_CONFLICT)
        if expected_status is ToolOperationStatus.FAILED and (
            record.error_payload != expected_payload
            or record.error_code != expected_error
        ):
            raise AIError(ErrorCode.TOOL_OPERATION_CONFLICT)

    async def _payload(self, data: bytes) -> StoredPayload:
        payload = await store_attachment_payload(
            data, format="model-messages", write_object=lambda body: put_runtime_object(
                self._checkpoint_objects, self._object_keys, PersistenceDomain.CHECKPOINT,
                self._tenant_id, body,
            ),
        )
        return payload if payload is not None else StoredPayload.inline_bytes(data)

    async def _arguments_payload(self, args: dict[str, Any]) -> StoredPayload:
        return StoredPayload.inline_bytes(canonical_json_bytes(_portable_arguments(args)))

    async def _payload_bytes(self, payload: StoredPayload) -> bytes:
        if payload.encoding == "json-attachments":
            return await read_attachment_payload(
                payload, read_object=lambda ref: read_runtime_object(self._checkpoint_objects, ref),
            )
        if payload.kind == "inline":
            value = payload.decode()
            if not isinstance(value, bytes):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "tool_payload", "reason": "inline_payload_not_bytes"},
                )
            return value
        if payload.ref is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "tool_payload", "reason": "object_reference_missing"},
            )
        return await read_runtime_object(self._checkpoint_objects, payload.ref)

    def _run_id(self, ctx: PydanticRunContext[None]) -> str:
        del ctx
        return self._agent_run_id


def _portable_arguments(args: dict[str, Any]) -> dict[str, Any]:
    try:
        value = _portable_value(args)
        normalized = normalize_json_value(value)
    except (TypeError, ValueError) as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
    if not isinstance(normalized, dict):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    return normalized


def _portable_value(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        normalized = [_portable_value(item) for item in value]
        return [
            item
            for _, item in sorted(
                (canonical_json_bytes(normalize_json_value(item)), item)
                for item in normalized
            )
        ]
    if isinstance(value, list):
        return [_portable_value(item) for item in value]
    if isinstance(value, tuple):
        return [_portable_value(item) for item in value]
    if isinstance(value, Mapping) and all(
        isinstance(key, str) for key in value
    ):
        return {key: _portable_value(item) for key, item in value.items()}
    return TypeAdapter(object).dump_python(value, mode="json")


__all__ = [
    "RuntimeToolOperationBridge",
    "PendingToolOperations",
    "ToolOperationBridge",
    "ToolAdmissionBoundary",
    "ToolTerminalBoundary",
    "ToolUnknownBoundary",
    "ToolOperationAdmission",
    "ToolOperationRecord",
    "ToolStateRepository",
]
