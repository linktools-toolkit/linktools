#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Attached Graph execution lifecycle, using the existing runtime turn owner."""

import asyncio
from ._terminal_handoff import (
    _terminal_error_payload,
    _terminal_record,
)
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from linktools.core import environ
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
)
from ..agent import AgentBinding, AgentBindingContract
from ..spec import RepositoryInstructions
from ._feature_policy import _runtime_feature_policy
from ..inputs import stored_input_attachment_views
from ..persistence import MessageArchive
from ..persistence.runs import NativeCheckpoint
from ..core import (
    ExecutionEventType,
    ExecutionStatus,
    IdempotencyStatus,
    JsonValue,
    OperationLedgerInput,
    OperationLedgerRecord,
    Principal,
    ResourceKind,
    StopReason,
    UsageMetrics,
    canonical_json_bytes,
    canonical_sha256,
    agent_conversation_id as make_agent_conversation_id,
    agent_run_id as make_agent_run_id,
)
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ..storage import (
    StoredPayload,
    TurnCoordination,
)
from ._execution import _require_atomic_execution_trace
from ..model.messages import encode_model_messages
from ._tool import RuntimeToolOperationBridge
from ..execution import ExecutionRequest
from ..persistence.graph_turns import GraphCancelOwner, GraphDeferredWait
from ..persistence.contracts import (
    AgentAttemptClaim,
    ExecutionRecoveryState,
)
from ..execution import (
    ExecutionRecord,
    ExecutionHandle,
    ExecutionStartReservation,
    ExecutionTerminalCommit,
    IdempotencyRecord,
    ResultRecord,
)
from ..persistence.runs import ExecutionTerminalSealPlan, RuntimeAgentRunStore
from ..persistence.state import Observed
from ..persistence import SqlStepStore
from ._recovery_coordinator import _DeferredResume
from ._turn_owner import _InitialAttemptCapture, _OwnedExecutionTurn

if TYPE_CHECKING:
    from ..core import AuthorizationPolicy
    from ..persistence.turns import SessionTurnKey, SqlSessionTurns
    from ..persistence import NativeMessageRoot
    from ..persistence.contracts import TaskRepository
    from ..task import TaskGraphAdmission, TaskLease, TaskNodeInvocation
    from ._regenerable_turn import _RegenerableTurnRunner
    from ._regenerable_turn import _AttachedGraphTurn
    from ._local import LocalExecutionBackend

_logger = environ.get_logger("ai.runtime.local")


class _AttachedGraphExecution:
    """Coordinate attached Graph worker admission, fencing, recovery and terminal settlement."""

    def __init__(self, backend: "LocalExecutionBackend") -> None:
        self._backend = backend

    async def hydrate_recovery(
        self, execution: ExecutionRecord, key: "SessionTurnKey", generation: int, *,
        runner: "_RegenerableTurnRunner", principal: Principal, authorization: "AuthorizationPolicy", ready: bool = False,
    ) -> "_AttachedGraphTurn":
        """Restore the originally admitted prefix, without reopening mutable workspace inputs."""
        from ..core import AuthorizationAction, ImmutableJsonMapping, ResourceRef
        from ..persistence.turns import decode_session_lineage
        from ._regenerable_turn import _AttachedGraphTurn, _TURN_BYTES, _TERMINAL_RESERVE

        if (execution.execution_id != key.turn_id or execution.session_id is not None
                or not execution.requires_task_invocation_capture or (not ready and execution.producer_generation != 0)
                or principal.tenant_id != self._backend._tenant_id
                or (principal.principal_id, principal.kind) != (execution.principal_id, execution.principal_kind)):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        await authorization.authorize(principal, AuthorizationAction.EXECUTION_RECOVER,
            ResourceRef(ResourceKind.EXECUTION, key.turn_id, self._backend._tenant_id, execution.principal_id))
        await authorization.authorize(principal, AuthorizationAction.SESSION_READ,
            ResourceRef(ResourceKind.SESSION, key.session_id, self._backend._tenant_id))
        turns = runner._store
        session = await turns.get_session(key.session_id)
        if session is None or session["active_turn_id"] != key.turn_id.encode("utf-8"):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"recovery_stage": "graph_turn", "reason": "linked_turn_not_active"},
            )
        lineage = decode_session_lineage(session["lineage_json"])
        await runner._authorize_lineage(lineage, principal=principal, tenant_id=self._backend._tenant_id, authorization=authorization)
        row = await turns.get_turn_for_recovery(key)
        if row is None or row["state"] != ("ready" if ready else "accepted") or row["generation"] != generation:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"recovery_stage": "graph_turn", "reason": "linked_turn_state_or_generation_unconfirmed"},
            )
        request = row["request_json"]
        if (request.get("graph_execution") != key.turn_id or "cwd" not in request
                or "repository_instructions" not in request or request.get("principal") != {
                    "principal_id": principal.principal_id, "tenant_id": self._backend._tenant_id, "kind": principal.kind,
                }
                or not isinstance(execution.binding, AgentBindingContract)
                or row["binding_json"] != execution.binding.to_payload()):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_recovery", "reason": "turn_request_or_frozen_binding_mismatch"},
            )
        _require_atomic_execution_trace(execution.durable_trace, self._backend._execution_trace_atomic)
        cwd = request["cwd"]
        if cwd is not None:
            if self._backend._workspace is None:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED, "The admitted workspace is unavailable",
                    safe_details={"recovery_stage": "workspace", "reason": "admitted_workspace_unavailable"},
                )
            # Validate the stored relative path lexically. Do not resolve it
            # through the mutable workspace or discover the instruction files again.
            try:
                self._backend._workspace.validate_path(cwd)
            except ValueError as error:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "graph_recovery", "reason": "invalid_saved_working_directory"},
                ) from error
        frozen_instructions = request["repository_instructions"]
        instructions = None if frozen_instructions is None else RepositoryInstructions.from_payload(frozen_instructions)
        # This read resolves the admitted immutable native prompt, not the
        # request supplied by the current caller or its workspace.
        projection = await turns.get_history_turn(key, lineage=())
        if (projection is None or projection["graph_execution"] != key.turn_id
                or projection["generation"] != generation):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_recovery", "reason": "turn_projection_missing_or_mismatched"},
            )
        prompt = projection["prompt"]
        stored_input = projection["stored_input"]
        stored = runner._stored_input({"input": stored_input}) if stored_input is not None else None
        if stored is not None and stored != execution.stored_user_input:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_recovery", "reason": "stored_input_mismatch"},
            )
        restored = await runner._restore_prompt(prompt, stored)
        if stored is None and prompt != await self._backend.restore_user_input(execution):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_recovery", "reason": "stored_prompt_mismatch"},
            )
        context_from, through = row["context_from"], row["context_through"]
        session_context = request.get("session_context", "all")
        if (session_context != execution.session_context or through != row["turn_no"] - 1
                or through != session["last_turn_no"]):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_recovery", "reason": "session_context_or_turn_frontier_mismatch"},
            )
        # Recreate the accepted byte budget; durable native reference framing is
        # not a second logical request body and was not charged at admission.
        accepted_request = {name: value for name, value in request.items() if name not in {"input", "graph_execution"}}
        accepted_request["prompt"] = prompt
        if stored_input is not None:
            accepted_request["input"] = stored_input
        terminal_bytes = _TURN_BYTES - len(canonical_json_bytes({**accepted_request, "binding": row["binding_json"]}))
        if terminal_bytes < _TERMINAL_RESERVE:
            raise AIError(ErrorCode.CONTEXT_PAYLOAD_TOO_LARGE)
        history = await runner._read_admitted_history(
            key, context_from=context_from, context_through=through, lineage=lineage,
            session_context=execution.session_context, prompt=prompt, stored=stored,
        )
        return _AttachedGraphTurn(
            key, generation, row["turn_no"], prompt, tuple(history), terminal_bytes, session["revision"], cwd,
            context_from, through, ImmutableJsonMapping(request["session_metadata"]), execution.session_context,
            repository_instructions=instructions, stored_input=stored_input, model_prompt=None if isinstance(restored, str) else tuple(restored),
            attachments=() if stored is None else stored_input_attachment_views(stored),
        )

    async def recover_undispatched(
        self, execution: ExecutionRecord, *, runner: "_RegenerableTurnRunner",
        authorization: "AuthorizationPolicy", task_repository: "TaskRepository",
        task_invocation: "TaskNodeInvocation", recovery_operation: OperationLedgerRecord,
        record_task_invocation: Callable[[str, "TaskNodeInvocation"], Awaitable[None]],
    ) -> ExecutionHandle | None:
        """Restore only an expired, never-dispatched Graph turn owned by this Task lease."""
        from ._regenerable_turn import _LEASE_SECONDS

        if execution.session_id is not None or not execution.requires_task_invocation_capture:
            return None
        turns = runner._store
        linked = await turns.linked_graph_turn(execution.execution_id)
        if linked is None:
            return None
        key, generation = linked
        lease = task_invocation.task_lease
        principal = task_invocation.principal
        if (lease is None or task_invocation.execution_id != execution.execution_id
                or execution.producer_generation != 0 or execution.agent_run_seq != 0
                or execution.producer_claim_id is not None
                or not (execution.durable_trace or execution.restart_checkpoints)
                or self._backend._execution_buffer is not None
                or execution.status is not ExecutionStatus.STARTED
                or execution.recovery_state is not ExecutionRecoveryState.ADMITTED):
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_native_resume", "reason": "execution_not_eligible_for_native_resume"},
            )
        if not self._backend._accepting or self._backend.worker_installed(execution.execution_id):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        turn = await self.hydrate_recovery(
            execution, key, generation, runner=runner, principal=principal, authorization=authorization,
        )
        identity = await self._backend._recovery_idempotency(execution)
        if identity.status is not IdempotencyStatus.STARTED or execution.mode is None or execution.planning is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_recovery", "reason": "execution_start_receipt_or_settings_invalid"},
            )
        binding = await self._backend._execution_binding(execution)
        step_store = (self.require_step_launch(execution, runner, binding)
                      if execution.restart_checkpoints else None)
        request = ExecutionRequest(
            turn.model_prompt or turn.prompt, principal, identity.idempotency_key, execution.memory_scope, execution.mode,
            execution.planning, execution.thinking, correlation=execution.correlation,
            tool_effects=execution.tool_effects, tool_response_ref=execution.tool_response_ref,
            session_context=execution.session_context, resolved_binding=binding,
        )
        await self._backend._validate_start(request, execution)
        started, generation = await self._backend._runtime_commands.graph_authority.claim_expired_undispatched_turn(
            execution, turns=turns, key=key, generation=generation, task_repository=task_repository,
            task_lease=lease, recovery_operation=recovery_operation, lease_seconds=_LEASE_SECONDS,
            _native_step=step_store,
        )
        return await self.dispatch(
            request, started, identity, replace(turn, generation=generation), runner=runner,
            task_repository=task_repository, task_invocation=task_invocation,
            record_task_invocation=record_task_invocation,
        )

    async def resume_ready(
        self, execution: ExecutionRecord, *, runner: "_RegenerableTurnRunner",
        authorization: "AuthorizationPolicy", graph: GraphDeferredWait,
        task_invocation: "TaskNodeInvocation", recovery_operation: OperationLedgerInput | None,
    ) -> ExecutionHandle | None:
        """Reacquire only the original READY Graph turn and its settled checkpoint."""
        from ..model.messages import native_checkpoint_messages
        from ._regenerable_turn import _LEASE_SECONDS

        principal = task_invocation.principal
        if (graph.turns is not runner._store or graph.task_lease != task_invocation.task_lease
                or task_invocation.execution_id != execution.execution_id
                or execution.status is not ExecutionStatus.WAITING_DEFERRED
                or execution.recovery_state is not ExecutionRecoveryState.WAITING
                or execution.recovery is None or execution.recovery.pending_tools is None):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not self._backend._accepting or self._backend.worker_installed(execution.execution_id):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        self.require_step_source(execution, graph.turns)
        turn = await self.hydrate_recovery(
            execution, graph.key, graph.generation, runner=runner, principal=principal,
            authorization=authorization, ready=True,
        )
        continuation = execution.recovery.pending_tools
        resolved = await self._backend._recovery_coordinator._load_deferred_results(
            execution, continuation, settled_only=True,
        )
        if resolved is None:
            return None
        state = self._backend._execution.executions.state_store
        source: tuple[NativeMessageRoot, str, int] | None = None

        def capture_source(root: NativeMessageRoot, digest: str, size: int) -> None:
            nonlocal source
            source = root, digest, size

        async def capture(group):
            return await group.transaction(state).run_sql(
                graph.turns._context,
                lambda sql: graph.step_store.capture_turn_checkpoint(
                    sql, run_id=continuation.source_agent_run_id, conversation_id=graph.step_conversation_id,
                    replay_key=graph.checkpoint_id, source=capture_source,
                ),
            )

        hydrate = await state.storage_group.read_many((state,), capture)
        if hydrate is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_native_resume", "reason": "interrupted_checkpoint_missing"},
            )
        snapshot = NativeCheckpoint.decode(await hydrate())
        if not isinstance(snapshot, NativeCheckpoint) or snapshot.state != "interrupted":
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_resume", "reason": "interrupted_checkpoint_invalid"},
            )
        history = tuple(native_checkpoint_messages(snapshot.messages, restore=True))
        if source is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_native_resume", "reason": "checkpoint_archive_reference_missing"},
            )
        digest, size = MessageArchive().snapshot(history).encoded_digest()
        if (source[1:] != (digest, size) or source[0].count != len(history)
                or history[:len(turn.history)] != turn.history
                or not graph.step_store.can_reuse_message_root(source[0], raw_digest=digest, raw_size=size)):
            # The original checkpoint is the only authority for the earlier
            # attempt. Do not copy or synthesize a new Trace prefix.
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_native_resume", "reason": "checkpoint_archive_reference_mismatched"},
            )
        identity = await self._backend._recovery_idempotency(execution)
        if identity.status is not IdempotencyStatus.STARTED or execution.mode is None or execution.planning is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_resume", "reason": "execution_start_receipt_or_settings_invalid"},
            )
        binding = await self._backend.validate_recovery_inputs(execution)
        request = ExecutionRequest(
            turn.model_prompt or turn.prompt, principal, identity.idempotency_key, execution.memory_scope, execution.mode,
            execution.planning, execution.thinking, correlation=execution.correlation,
            tool_effects=execution.tool_effects, tool_response_ref=execution.tool_response_ref,
            session_context=execution.session_context, resolved_binding=binding,
        )
        await self._backend._validate_start(request, execution)
        resumed = await self._backend._runtime_commands.deferred_commands.claim_deferred_resume_checkpoint(
            execution_id=execution.execution_id, tenant_id=self._backend._tenant_id,
            expected_execution_revision=execution.revision, expected_event_seq=execution.event_seq,
            expected_agent_run_seq=execution.agent_run_seq, expected_pending_tools=continuation,
            background_tasks=self._backend._execution_task_set(execution.execution_id),
            recovery_operation=recovery_operation, _graph_ready=(graph, _LEASE_SECONDS),
        )
        observed = await self._backend._execution.executions.get_observed(execution.execution_id, tenant_id=self._backend._tenant_id)
        if observed is None or observed.value != resumed:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_native_resume", "reason": "claimed_producer_not_observed"},
            )
        resume = _DeferredResume(
            resumed, history, resolved, resumed.producer_generation, binding,
            snapshot.output_retries_used,
        )
        return await self.launch(
            request, identity, observed, replace(turn, generation=graph.generation + 1), graph.turns,
            principal=principal, terminal_notice=runner._terminal, producer_stopped=runner._producer_stopped,
            task_repository=graph.task_repository, task_lease=graph.task_lease, resume=resume, graph_resume_source=source,
        )

    def require_step_source(self, execution: ExecutionRecord, turns: "SqlSessionTurns") -> SqlStepStore:
        if (not isinstance(self._backend._run_store, RuntimeAgentRunStore) or turns.transcript_state_store is None
                or execution.durable_trace and not self._backend._run_store.can_join_graph_step_projection()):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        native = self._backend._run_store.step_store
        state = self._backend._execution.executions.state_store
        if (not isinstance(native, SqlStepStore) or native.backup_source is None
                or execution.native_step_source != native.backup_source
                or not turns.shares_transcript_checkpoint(native, state)):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)

        return native

    def require_step_launch(
        self, execution: ExecutionRecord, runner: "_RegenerableTurnRunner", binding: AgentBinding,
    ) -> SqlStepStore:
        native = self.require_step_source(execution, runner._store)
        if (self._backend._queue_deferred_graph is None
                or execution.durable_trace and not runner._observes_turn_trace(binding)):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        policy = _runtime_feature_policy(binding.compiled_agent.runtime_contributions)
        if not policy.supports_shared_trace_commit:
            # Native Step and Trace must publish through the shared synchronous
            # boundary, not an independently sealed buffer.
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        return native

    async def start(
        self, request: ExecutionRequest, reservation: ExecutionStartReservation, *,
        session_id: str, session_row: Mapping[str, object],
        runner: "_RegenerableTurnRunner", authorization: "AuthorizationPolicy",
        task_repository: "TaskRepository", task_admission: "TaskGraphAdmission",
        task_invocation: "TaskNodeInvocation", dependency_hold_id: str | None,
        record_task_invocation: Callable[[str, "TaskNodeInvocation"], Awaitable[None]],
    ) -> ExecutionHandle:
        """Claim a real Graph-bound canonical turn before entering local lifecycle."""
        execution = reservation.execution
        if (request.files
                or not (execution.durable_trace or execution.restart_checkpoints)
                or self._backend._execution_buffer is not None):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        binding = await self._backend._execution_binding(execution, request.resolved_binding)
        if execution.restart_checkpoints:
            self.require_step_launch(execution, runner, binding)
        request = replace(request, resolved_binding=binding)
        await self._backend._validate_start(request, execution)
        lease = task_invocation.task_lease
        if lease is None:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        identity = reservation.idempotency
        if dependency_hold_id is not None:
            if not dependency_hold_id.strip():
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            reservation = replace(reservation, execution=replace(
                execution, dependency_hold_ids=(dependency_hold_id,),
            ))
        receipt, turn = await runner._reserve_attached_graph_turn(
            self._backend._runtime_commands, reservation, session_id=session_id, session=session_row,
            request_key=canonical_sha256([identity.scope, identity.idempotency_key]),
            prompt=request.user_prompt, principal=request.principal, tenant_id=self._backend._tenant_id,
            authorization=authorization, task_repository=task_repository,
            task_admission=task_admission, task_invocation=task_invocation, binding=binding,
        )
        if receipt.idempotency.request_digest != identity.request_digest:
            raise AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
        if not receipt.created:
            if (receipt.execution.status is ExecutionStatus.PENDING_START
                    or receipt.execution.status is ExecutionStatus.STARTED
                    and receipt.execution.producer_generation == 0):
                # No confirmed producer: replay is only observation, not permission
                # to install a new worker or advance the Graph turn generation.
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "graph_admission_readback", "reason": "owner_not_confirmed"},
                )
            if dependency_hold_id is not None and dependency_hold_id not in receipt.execution.dependency_hold_ids:
                await self._backend._execution.executions.acquire_dependency_hold(
                    receipt.execution.execution_id, tenant_id=self._backend._tenant_id, hold_id=dependency_hold_id,
                )
            return ExecutionHandle(receipt.execution.execution_id)
        assert turn is not None
        runner._admitted(turn)
        return await self.dispatch(
            request, receipt.execution, receipt.idempotency, turn, runner=runner,
            task_repository=task_repository, task_invocation=task_invocation,
            record_task_invocation=record_task_invocation,
        )

    async def dispatch(
        self, request: ExecutionRequest, started: ExecutionRecord, identity: IdempotencyRecord,
        turn: "_AttachedGraphTurn", *, runner: "_RegenerableTurnRunner",
        task_repository: "TaskRepository", task_invocation: "TaskNodeInvocation",
        record_task_invocation: Callable[[str, "TaskNodeInvocation"], Awaitable[None]],
    ) -> ExecutionHandle:
        turns = runner._store
        lease = task_invocation.task_lease
        if (lease is None or started.status is not ExecutionStatus.STARTED
                or started.producer_generation != 0 or identity.status is not IdempotencyStatus.STARTED):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_dispatch", "reason": "initial_lease_or_start_receipt_invalid"},
            )
        graph_launch = (turns, turn.key, turn.generation, task_repository, lease)
        # The Task runner otherwise records this only after start returns, when
        # the provider can already be running. A failed capture must not dispatch.
        await record_task_invocation(started.execution_id, task_invocation)
        try:
            claimed = await self._backend._runtime_commands.start_commands.commit_agent_attempt_checkpoint(
                AgentAttemptClaim(
                    execution_id=started.execution_id, expected_execution_revision=started.revision,
                    expected_agent_run_seq=started.agent_run_seq, expected_recovery_state=started.recovery_state,
                ),
                _graph_launch=graph_launch,
            )
        except AIError as error:
            if error.code not in {ErrorCode.STORAGE_CONFLICT, ErrorCode.EXECUTION_CANCELLED}:
                # In particular an unknown commit stays unknown: never rerun the
                # producer CAS or route into ordinary launch.
                raise
            state = await self._backend._runtime_commands.graph_authority.observe_turn(
                turns=turns, key=turn.key, generation=turn.generation,
            )
            if state is not None and state[1] in {"cancelling", "cancelled", "succeeded", "failed"}:
                return ExecutionHandle(state[0].execution_id, task_invocation_captured=True)
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "graph_admission_readback", "reason": "failed_claim_has_no_terminal_or_cancelling_owner"},
            ) from error
        handle = await self.launch(
            request, identity, claimed, turn, turns, principal=request.principal,
            terminal_notice=runner._terminal, producer_stopped=runner._producer_stopped,
            task_repository=task_repository, task_lease=lease,
        )
        return replace(handle, task_invocation_captured=True)

    async def launch(
        self, request: ExecutionRequest, identity: IdempotencyRecord,
        claimed: Observed[ExecutionRecord], turn: "_AttachedGraphTurn", turns: "SqlSessionTurns",
        *, principal: Principal, terminal_notice: Callable[..., None],
        producer_stopped: "Callable[[_AttachedGraphTurn], None]",
        task_repository: "TaskRepository", task_lease: "TaskLease",
        resume: _DeferredResume | None = None,
        graph_resume_source: "tuple[NativeMessageRoot, str, int] | None" = None,
    ) -> ExecutionHandle:
        """Take local ownership only after the native and Execution attempt claims committed."""
        execution = claimed.value
        if (identity.resource_id != turn.key.turn_id or identity.status is not IdempotencyStatus.STARTED
                or execution.execution_id != turn.key.turn_id
                or not execution.requires_task_invocation_capture or execution.session_id is not None
                or execution.status is not ExecutionStatus.STARTED
                or execution.recovery_state is not ExecutionRecoveryState.ACTIVE
                or execution.producer_claim_id is None
                or self._backend._execution_buffer is not None
                or request.principal != principal or principal.tenant_id != self._backend._tenant_id
                or (principal.principal_id, principal.kind) != (execution.principal_id, execution.principal_kind)):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if not self._backend._accepting:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        binding = await self._backend._execution_binding(execution, request.resolved_binding)
        request = replace(request, user_prompt=turn.model_prompt or turn.prompt, files=(), resolved_binding=binding)
        await self._backend._validate_start(request, execution)

        async def admit(_coordination: TurnCoordination | None) -> ExecutionHandle:
            self._backend._live_broker.register_local_producer(execution.execution_id, execution.event_seq)
            self._backend._terminal_events[execution.execution_id] = asyncio.Event()
            worker = asyncio.create_task(self._backend._run(
                request, execution, resume=resume, graph_resume_source=graph_resume_source, initial_attempt=_InitialAttemptCapture(execution, None),
                producer_generation=execution.producer_generation,
            ), name=f"ai-execution-{execution.execution_id}")
            self._backend._tasks[execution.execution_id] = worker
            worker.add_done_callback(lambda completed: self._backend._task_done(execution.execution_id, completed))
            return ExecutionHandle(execution.execution_id)

        return await self._backend.turn_lifecycle.run_turn(
            ExecutionStartReservation(execution, identity), principal, admit,
            _graph_claim=(turn, turns, claimed, terminal_notice, producer_stopped, task_repository, task_lease),
        )

    async def watch(self, owner: _OwnedExecutionTurn) -> None:
        from ._regenerable_turn import _LEASE_SECONDS

        turn, turns = owner.graph_turn, owner.graph_turns
        assert turn is not None and turns is not None
        cancelling = False
        try:
            while True:
                await asyncio.sleep(_LEASE_SECONDS / 3)
                if await self._backend._runtime_commands.graph_authority.renew_turn(
                    turns=turns, key=turn.key, generation=turn.generation,
                    lease_seconds=_LEASE_SECONDS, cancelling=cancelling,
                ):
                    continue
                if not cancelling and await self._backend._runtime_commands.graph_authority.renew_turn(
                    turns=turns, key=turn.key, generation=turn.generation,
                    lease_seconds=_LEASE_SECONDS, cancelling=True,
                ):
                    cancelling = True
                    worker = self._backend._tasks.get(turn.key.turn_id)
                    if worker is not None:
                        scope = self._backend._handoff_scopes.get(turn.key.turn_id)
                        if scope is not None:
                            scope.cancel_tools()
                        self._backend._request_worker_cancel(turn.key.turn_id, worker)
                    continue
                self._backend.turn_lifecycle.stop_owned_turn(owner)
                return
        except Exception:
            self._backend.turn_lifecycle.stop_owned_turn(owner)
            raise

    async def settle_cold_cancel(
        self, current: ExecutionRecord, *, turns: "SqlSessionTurns", key: "SessionTurnKey",
        generation: int, turn_no: int, task_repository: "TaskRepository",
        node_id: str, operation: OperationLedgerRecord,
    ) -> ExecutionRecord:
        """Finish cold Stop from the existing Graph cancellation authority."""
        from ._regenerable_turn import _LEASE_SECONDS

        owner = GraphCancelOwner(node_id, operation)
        step = None
        if current.restart_checkpoints:
            self.require_step_source(current, turns)
            if current.agent_run_seq < 1:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "graph_terminal_settlement", "reason": "agent_run_missing"},
                )
            step = (
                self._backend._run_store.step_store,
                make_agent_run_id(namespace=self._backend._namespace, tenant_id=self._backend._tenant_id,
                                  execution_id=key.turn_id, agent_run_seq=current.agent_run_seq),
                make_agent_conversation_id(namespace=self._backend._namespace, tenant_id=self._backend._tenant_id, execution_id=key.turn_id),
            )
        current, generation = await self._backend._runtime_commands.graph_authority.claim_expired_linked_cancellation(
            current, turns=turns, key=key, generation=generation,
            task_repository=task_repository, task_lease=owner, lease_seconds=_LEASE_SECONDS, _cold_step=step,
        )
        now = datetime.now(timezone.utc)
        code = ErrorCode.EXECUTION_CANCELLED.value
        terminal = await self._backend._runtime_commands._commit_canonical_graph_terminal(
            ExecutionTerminalCommit(
                current.revision, current.event_seq,
                _terminal_record(current, ExecutionStatus.CANCELLED, now, error_code=code),
                ResultRecord(None, StopReason.CANCELLED, UsageMetrics(), now),
                ExecutionEventType.EXECUTION_CANCELLED, {"error_code": code},
                producer_generation=current.producer_generation,
            ),
            expected_execution=current, turns=turns, key=key, generation=generation, turn_no=turn_no,
            _cold_graph_task=(task_repository, owner),
            _graph_step_checkpoint=None if step is None else (*step, None, 0),
        )
        return terminal.execution

    async def commit_success(
        self,
        current: ExecutionRecord,
        binding: AgentBinding,
        output: JsonValue,
        usage: UsageMetrics,
        agent_run_id: str,
        *,
        messages: Sequence[ModelMessage],
        turn: "_AttachedGraphTurn",
        turns: "SqlSessionTurns",
        producer_generation: int,
    ) -> ExecutionRecord:
        """Settle a proven attached producer using one normalized transcript."""
        from ..model.messages import canonical_structured_output_reference
        from ._regenerable_transcript import prepare_native_turn_transcript

        spec = binding.binding_contract.agent_spec
        structured = binding.output_binding.mode == "structured"
        context_messages, transcript, binding_refs = prepare_native_turn_transcript(
            turn.model_prompt or turn.prompt, turn.history, messages, output,
            instructions=spec.instructions, system_prompt=spec.system_prompt, structured=structured,
        )
        shared_source = current.durable_trace or current.restart_checkpoints
        output_ref = canonical_structured_output_reference(
            messages[len(turn.history):] if shared_source else transcript,
        ) if structured else None
        encoded_body = len(encode_model_messages(transcript))
        if output_ref is not None:
            encoded_body += len(canonical_json_bytes({"output_ref": list(output_ref)}))
        encoded_refs = len(canonical_json_bytes([list(item) for item in binding_refs])) if binding_refs else 0
        if encoded_body + encoded_refs > turn.terminal_bytes:
            raise AIError(ErrorCode.CONTEXT_PAYLOAD_TOO_LARGE)

        now = datetime.now(timezone.utc)
        commit = ExecutionTerminalCommit(
            current.revision,
            current.event_seq,
            _terminal_record(current, ExecutionStatus.SUCCEEDED, now, error_code=None),
            ResultRecord(StoredPayload.inline_json(output), StopReason.END_TURN, usage, now),
            ExecutionEventType.EXECUTION_SUCCEEDED,
            {"agent_run_id": agent_run_id},
            producer_generation=producer_generation,
        )
        return await self.settle(
            current, commit, turn=turn, turns=turns, producer_generation=producer_generation,
            transcript=None if shared_source else transcript,
            binding_refs=() if shared_source else binding_refs, output_ref=output_ref,
            trace_run_id=agent_run_id, trace_messages=messages if shared_source else None,
            notice_messages=context_messages,
        )

    async def commit_error(
        self,
        current: ExecutionRecord,
        status: ExecutionStatus,
        usage: UsageMetrics,
        *,
        turn: "_AttachedGraphTurn",
        turns: "SqlSessionTurns",
        producer_generation: int,
        error_code: str,
        safe_error_details: Mapping[str, JsonValue],
        error_diagnostics: ErrorDiagnostics | None = None,
        agent_run_id: str | None = None,
    ) -> ExecutionRecord:
        """Settle an attached local failure or a durable cancellation claim without a body."""
        if status is ExecutionStatus.CANCELLED:
            if (current.status is not ExecutionStatus.CANCELLING
                    or error_code != ErrorCode.EXECUTION_CANCELLED.value or error_diagnostics is not None):
                raise AIError(ErrorCode.EXECUTION_RESULT_CONFLICT)
            event_type, stop_reason = ExecutionEventType.EXECUTION_CANCELLED, StopReason.CANCELLED
        elif status is ExecutionStatus.FAILED and current.status is ExecutionStatus.STARTED and error_code:
            event_type, stop_reason = ExecutionEventType.EXECUTION_FAILED, StopReason.ERROR
        else:
            raise AIError(ErrorCode.EXECUTION_RESULT_CONFLICT)
        now = datetime.now(timezone.utc)
        commit = ExecutionTerminalCommit(
            current.revision,
            current.event_seq,
            _terminal_record(current, status, now, error_code=error_code,
                             safe_error_details=safe_error_details, error_diagnostics=error_diagnostics),
            ResultRecord(None, stop_reason, usage, now),
            event_type,
            _terminal_error_payload(error_code, safe_error_details, error_diagnostics),
            producer_generation=producer_generation,
        )
        return await self.settle(
            current, commit, turn=turn, turns=turns, producer_generation=producer_generation,
            trace_run_id=agent_run_id,
        )

    async def settle(
        self,
        current: ExecutionRecord,
        commit: ExecutionTerminalCommit,
        *,
        turn: "_AttachedGraphTurn",
        turns: "SqlSessionTurns",
        producer_generation: int,
        transcript: Sequence[ModelMessage] | None = None,
        binding_refs: tuple[tuple[int, int | None], ...] = (),
        output_ref: tuple[int, int] | None = None,
        trace_run_id: str | None = None,
        trace_messages: Sequence[ModelMessage] | None = None,
        notice_messages: tuple[ModelMessage, ...] = (),
    ) -> ExecutionRecord:
        if current.durable_trace and (
            not isinstance(self._backend._agent_run_lifecycle, RuntimeAgentRunStore)
            or self._backend._execution_buffer is not None
        ):
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        plan: ExecutionTerminalSealPlan | None = None
        trace_root = None
        raw_suffix = None
        step_suffix = None
        committed = None
        owner = self._backend.turn_lifecycle.owners.get(current.execution_id)
        step_alias = None if owner is None else owner.graph_step_alias
        status = commit.execution.status
        if current.restart_checkpoints and status is ExecutionStatus.SUCCEEDED and step_alias is None:
            raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
        try:
            if current.durable_trace:
                trace = self._backend._agent_run_lifecycle
                plan = await trace.prepare_execution_terminal_seal(
                    execution_id=current.execution_id,
                    agent_run_ids=() if trace_run_id is None else (trace_run_id,),
                    binding_digest=current.binding_digest,
                    **({} if step_alias is None else {"native_alias": step_alias}),
                )
                if commit.execution.status is ExecutionStatus.SUCCEEDED:
                    if trace_run_id is None or trace_messages is None:
                        raise AIError(
                            ErrorCode.STORAGE_INTEGRITY_ERROR,
                            safe_details={"phase": "graph_settlement", "reason": "trace_run_or_messages_missing"},
                        )
                    trace_root = await trace.capture_attached_trace_suffix(
                        plan, execution_id=current.execution_id, agent_run_id=trace_run_id,
                        producer_generation=producer_generation, approved_prefix=turn.history,
                        result_messages=trace_messages,
                        native_alias=None if step_alias is None else step_alias[1],
                    )
                    raw_suffix = tuple(trace_messages[len(turn.history):])
            elif current.restart_checkpoints and status is ExecutionStatus.SUCCEEDED:
                assert step_alias is not None
                step_run, root, recorded = step_alias
                prefix = len(turn.history)
                prompt = turn.model_prompt
                media = prompt is not None and not isinstance(prompt, str) and any(
                    isinstance(item, BinaryContent) for item in prompt
                )
                if (trace_run_id != step_run or trace_messages is None or root.count != len(recorded)
                        or root.count <= prefix or (not media and tuple(trace_messages) != tuple(recorded))):
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                # The complete Step owns the context projection; its consumed
                # attachments need not match the live provider representation.
                # Grouped settlement verifies the exact root and terminal output.
                recorded_suffix = tuple(recorded[prefix:])
                if output_ref is not None:
                    from ..model.messages import canonical_structured_output_reference

                    output_ref = canonical_structured_output_reference(recorded_suffix)
                step_suffix = (root.slice(prefix, root.count), recorded_suffix)
            async with self._backend.publication.lock(current.execution_id):
                owner = self._backend.turn_lifecycle.owners.get(current.execution_id)
                if owner is None or owner.producer_generation != producer_generation:
                    raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                if commit.execution.status is not ExecutionStatus.CANCELLED:
                    self._backend.turn_lifecycle.require_dispatch(owner)
                checkpoint: tuple[SqlStepStore, str, str, str | None, int] | None = owner.graph_step_checkpoint
                if current.restart_checkpoints and status is not ExecutionStatus.SUCCEEDED:
                    if (current.recovery is None or current.recovery.pending_tools is not None
                            or current.recovery_state is not ExecutionRecoveryState.ACTIVE):
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"phase": "graph_split_settlement", "reason": "active_checkpoint_not_confirmed"},
                        )
                    marker = owner.graph_step_terminal_marker
                    if marker is None or marker[1].outcome != status.value.lower():
                        raise AIError(
                            ErrorCode.STORAGE_RECOVERY_REQUIRED,
                            safe_details={"phase": "graph_split_settlement", "reason": "terminal_marker_missing_or_mismatched"},
                        )
                    native, event = marker
                    if trace_run_id != event.run_id or event.conversation_id is None:
                        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
                    if checkpoint is None:
                        # Failed/cancelled native runs can supply a committed
                        # lifecycle marker with no COMPLETE transcript snapshot.
                        checkpoint = (
                            native, event.run_id, event.conversation_id, None, len(turn.history),
                        )
                if current.restart_checkpoints != (checkpoint is not None):
                    raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING)
                pending = await self._backend.publication.source_prefix(current.execution_id)
                committed = await self._backend._runtime_commands._commit_canonical_graph_terminal(
                    commit, expected_execution=current, turns=turns, key=turn.key,
                    generation=turn.generation, turn_no=turn.number, transcript=transcript,
                    binding_refs=binding_refs, output_ref=output_ref, pending_events=pending,
                    _graph_trace_plan=plan, _graph_trace_suffix=trace_root,
                    _graph_trace_messages=raw_suffix, _graph_step_checkpoint=checkpoint,
                    **({} if step_suffix is None else {"_native_step_suffix": step_suffix}),
                    start_identity=(owner.reservation.idempotency
                                    if owner.reservation.idempotency.status is IdempotencyStatus.STARTED else None),
                )
                owner.graph_terminal_confirmed = True
                self._backend.publication.confirm_source(current.execution_id, len(pending))
                self._backend.publication.confirm_committed(
                    current.execution_id, pending_count=len(pending), durable_seq=committed.execution.event_seq,
                )
        except BaseException as error:
            if committed is not None:
                _logger.error("attached Graph local audit finalization failed after durable commit: execution=%s",
                              current.execution_id, exc_info=True)
            elif plan is not None and not (
                isinstance(error, AIError) and error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
            ):
                await self._backend._agent_run_lifecycle.discard_execution_terminal_seal(plan)
            if committed is None:
                # An unknown acknowledgment retains the exact sealed attempt;
                # neither a fallback terminal write nor local success is valid.
                raise
        if plan is not None:
            try:
                await self._backend._agent_run_lifecycle.finalize_execution_terminal_seal(plan)
            except BaseException:
                _logger.error("attached Graph Trace finalization failed after durable commit: execution=%s",
                              current.execution_id, exc_info=True)
                try:
                    await asyncio.shield(self._backend._agent_run_lifecycle.reconcile_execution_terminal_seal(plan))
                except BaseException:
                    _logger.error("attached Graph Trace reconciliation remains unsettled: execution=%s",
                                  current.execution_id, exc_info=True)
        terminal_notice = owner.graph_terminal_notice
        if terminal_notice is not None:
            try:
                payload = commit.result.output
                terminal_notice(
                    turn, committed.execution.status.value.lower(),
                    output=None if payload is None else payload.decode(),
                    messages=notice_messages, error_code=committed.execution.error_code,
                    output_ref=output_ref,
                )
            except Exception:
                _logger.exception("attached Graph session terminal notice failed: execution=%s", current.execution_id)
        self._backend.publication.publish_terminal(
            current.execution_id, event_type=commit.terminal_event_type,
            payload=dict(commit.terminal_event_payload), durable_seq=committed.execution.event_seq,
        )
        return committed.execution

    def bind_tool_boundary(
        self, owner: _OwnedExecutionTurn, bridge: RuntimeToolOperationBridge,
    ) -> None:
        """Admit effects under both native Graph and Execution producer authority."""
        turn, turns = owner.graph_turn, owner.graph_turns
        assert turn is not None and turns is not None
        store, require_graph = self._backend._runtime_commands.graph_authority.producer_boundary(
            turns=turns, key=turn.key, generation=turn.generation,
        )
        repository = self._backend._execution.executions

        async def admit_tool(request, *, observed, event, known_new):
            async with owner.boundary:
                self._backend.turn_lifecycle.require_dispatch(owner)
                if owner.observed is None:
                    owner.observed = await repository.get_observed(turn.key.turn_id, tenant_id=self._backend._tenant_id)
                if owner.observed is None:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                receipt = await self._backend._runtime_commands.tool_commands.commit_tool_admission_boundary(
                    request, execution=owner.observed, observed=observed, known_new=known_new,
                    stores=(store,), write=require_graph,
                )
                owner.observed = receipt.execution
                return receipt.operation

        turn_owner = owner

        async def settle_tool(operation_id, *, tenant_id, owner: str, fence, observed, event,
                              result_payload=None, error_code=None, error_payload=None, record_update=None):
            if record_update is not None:
                async with turn_owner.boundary:
                    if turn_owner.observed is None:
                        raise AIError(ErrorCode.STORAGE_CONFLICT)
                    committed = await self._backend._runtime_commands.tool_commands.commit_tool_terminal_boundary(
                        operation_id, tenant_id=tenant_id, owner=owner, fence=fence,
                        execution=turn_owner.observed, observed=observed, result_payload=result_payload,
                        record_update=record_update,
                    )
                    turn_owner.observed = committed.execution
                    session = None if turn_owner.attempt is None else turn_owner.attempt.session
                    turn_owner.attempt = _InitialAttemptCapture(committed.execution.value, session)
                    return committed.operation, False
            # The exact effect receipt, not the live producer, owns a certain
            # result. Trace publishes from the original run; do not add a Step event.
            return await self._backend._runtime_commands.tool_commands.commit_tool_terminal(
                operation_id, tenant_id=tenant_id, owner=owner, fence=fence, observed=observed,
                result_payload=result_payload, error_code=error_code, error_payload=error_payload,
            )

        bridge.bind_boundaries(admission=admit_tool, terminal=settle_tool)
