#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent execution operations bound to one producer and captured behavior."""
from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence, Callable, Awaitable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, Literal, TypeVar
from pydantic import BaseModel
from linktools.core import environ
from ..agent import AgentBinding, AgentBindingContract, AgentCompiler, CompiledAgent, OutputBinding, bind_output
from ..session import SessionContext, normalize_session_context
from ..capability import MemoryCapability
from ._capabilities import runtime_feature_leaves
from ..core import (BudgetUsage, OperationLedgerInput, OperationLedgerRecord, ExecutionMode, JsonValue, RunBudget, Principal, ThinkingValue, ToolEffects, normalize_execution_mode,
                    normalize_thinking, overlay_correlation, validate_execution_request_key)
from ..errors import AIError, ErrorCode
from ..execution import (ExecutionHandle, Execution, ExecutionInputContext, ExecutionRequest,
    ExecutionView, ExecutionResult, CancelExecutionRequest, CancelExecutionResult, ExecutionHistoryService,
    ModelInteractionItem, ModelInteractionReadBoundary, ModelInteractionSubscription, UsageReadCutoff)
from ..session import ResumeSessionRequest
from ..execution.handle import ExecutionBinding, ExecutionTreeWatcher
from ..model import CanonicalUserInput, normalize_input_files
if TYPE_CHECKING:
    from ._execution import DefaultExecutionService
    from ..execution import ExecutionRecord
    from ..session import SessionService
    from ..task import TaskGraphAdmission, TaskNodeInvocation
    from ..inputs import InputCaptures
    from ..persistence import Persistence

AppT = TypeVar("AppT")
_logger = environ.get_logger("ai.agent")

@dataclass(frozen=True, slots=True)
class AgentExecutionPort(Generic[AppT]):
    persistence: Persistence
    compiled: CompiledAgent | None
    _binding_contract: AgentBindingContract | None
    _compiler: AgentCompiler
    _service: DefaultExecutionService
    _sessions: SessionService | None
    _operations: ExecutionBinding
    watch_tree: ExecutionTreeWatcher
    resolve_binding: Callable[[AgentBinding], Awaitable[AgentBinding]]
    default_principal: Principal
    correlation: Mapping[str, object]
    _captures: InputCaptures | None
    memory_scope: str | None = None
    captured: bool = False
    agent_id: str | None = None
    derivations: tuple[Mapping[str, object], ...] = ()
    resolve_current: Callable[
        [str, Sequence[Mapping[str, object]], type[BaseModel] | OutputBinding | None],
        Awaitable[AgentBinding],
    ] | None = None
    restore_binding: Callable[[AgentBindingContract], Awaitable[AgentBinding]] | None = None
    observed_binding: AgentBinding | None = None

    @property
    def binding_contract(self) -> AgentBindingContract:
        """Capture declaration semantics without resolving models for ordinary starts."""
        contract = self._binding_contract
        if contract is None and self.observed_binding is not None:
            contract = self.observed_binding.binding_contract
        if contract is None:
            if self.compiled is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                              safe_details={"reason": "agent_definition_unresolved"})
            contract = self._compiler.bind(self.compiled).binding_contract
            object.__setattr__(self, "_binding_contract", contract)
        return contract

    async def resolve_definition(self) -> AgentBinding:
        """Read the current declaration for inspection, without changing this port."""
        self._operations.ensure_open()
        if self.captured:
            return (
                await self.restore_binding(self.binding_contract)
                if self.restore_binding is not None
                else self._compiler.restore(self.binding_contract,
                                           model=None if self.compiled is None else self.compiled.model)
            )
        if self.resolve_current is None:
            if self.compiled is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={})
            return self._compiler.bind(self.compiled)
        agent_id = self.agent_id if self.compiled is None else self.compiled.spec.id
        if agent_id is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={})
        return await self.resolve_current(agent_id, self.derivations, None)

    def validate_persistence(self, persistence: Persistence) -> None:
        """Require this producer's exact persistence owner before checking the producer is open."""
        if self.persistence is not persistence:
            raise AIError(ErrorCode.RUNTIME_SERVICE_MISMATCH, safe_details={})
        self._operations.ensure_open()

    async def record_invocation(self, execution_id: str, invocation: TaskNodeInvocation) -> None:
        """Record the Task handoff when this producer has input capture enabled."""
        if self._captures is not None:
            await self._captures.record_invocation(execution_id, invocation)

    async def canonicalize_files(self, files: Sequence[str]) -> tuple[str, ...]:
        self._operations.ensure_open()
        if self._captures is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={})
        return await self._captures.canonicalize_files(files)

    async def materialize_input(self, prompt: CanonicalUserInput, files: Sequence[str] = ()) -> CanonicalUserInput:
        self._operations.ensure_open()
        if self._captures is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={})
        return await self._captures.materialize_input(prompt, files)

    async def resolve_contract(self, contract: AgentBindingContract) -> AgentBindingContract:
        self._operations.ensure_open()
        if self.restore_binding is not None:
            return (await self.restore_binding(contract)).binding_contract
        restored = self._compiler.restore(
            contract, model=None if self.compiled is None else self.compiled.model,
        )
        return (await self.resolve_binding(restored)).binding_contract

    def owns_execution(self, execution_id: str, *, tenant_id: str) -> bool:
        return self._service.runtime_backend().owns_execution(execution_id, tenant_id=tenant_id)

    async def settle_bound_graph_cancel(
        self, execution_id: str, *, node_id: str, operation: OperationLedgerRecord, principal: Principal,
    ) -> bool:
        self._operations.ensure_open()
        return await self._service.settle_bound_graph_cancel(
            execution_id, node_id=node_id, operation=operation, principal=principal,
        )

    async def is_linked_graph_turn(self, execution_id: str, *, principal: Principal) -> bool:
        self._operations.ensure_open()
        return await self._service.is_linked_graph_turn(execution_id, principal=principal)

    async def recover_bound_graph_turn(
        self, execution_id: str, *, task_invocation: TaskNodeInvocation,
        recovery_operation: OperationLedgerRecord, principal: Principal,
    ) -> bool:
        self._operations.ensure_open()
        return await self._service.recover_bound_graph_turn(
            execution_id, task_invocation=task_invocation, recovery_operation=recovery_operation, principal=principal,
        )

    async def reconcile_bound_graph_handoff(self, execution_id: str, *, principal: Principal) -> None:
        self._operations.ensure_open()
        await self._service.reconcile_bound_graph_handoff(execution_id, principal=principal)

    async def resume_bound_graph_turn(
        self, execution_id: str, *, task_invocation: TaskNodeInvocation,
    ) -> Literal["resumed", "waiting"] | None:
        self._operations.ensure_open()
        return await self._service.resume_bound_graph_turn(execution_id, task_invocation=task_invocation)

    async def recover_bound_execution(
        self, execution: ExecutionRecord, *, recovery_operation: OperationLedgerInput,
    ) -> ExecutionRecord:
        """Resume the producer after its task owner validates and authorizes the binding."""
        self._operations.ensure_open()
        spec = self.binding_contract.agent_spec
        if (
            not execution.requires_task_invocation_capture
            or not isinstance(execution.binding, AgentBindingContract)
            or execution.binding.agent_spec.id != spec.id
            or execution.binding.agent_spec.revision != spec.revision
            or recovery_operation.tenant_id != self.persistence.tenant_id
            or recovery_operation.execution_id != execution.execution_id
            or recovery_operation.resource_id != execution.execution_id
        ):
            raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details={})
        return await self._service.runtime_backend().recover_execution(
            execution.execution_id, tenant_id=recovery_operation.tenant_id,
            expected_revision=execution.revision, recovery_operation=recovery_operation,
        )

    async def get(
        self, execution_id: str, principal: Principal, *,
        cancel: Callable[[str | None, bool], Awaitable[CancelExecutionResult]] | None = None,
    ) -> Execution[AppT]:
        """Bind a handle; a Task owner may supply graph-aware cancellation."""
        self._operations.ensure_open()
        return Execution(self._operations, execution_id, principal, self.watch_tree, None, cancel)

    async def inspect(self, execution_id: str, *, principal: Principal) -> ExecutionView:
        return await self._service.inspect(execution_id, principal=principal)

    async def result(self, execution_id: str, *, principal: Principal) -> ExecutionResult:
        return await self._service.result(execution_id, principal=principal)

    async def result_payload_size(self, execution_id: str, *, principal: Principal) -> int:
        return await self._service.result_payload_size(execution_id, principal=principal)

    async def wait(
        self, execution_id: str, *, principal: Principal, timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        return await self._service.wait(execution_id, principal=principal, timeout_seconds=timeout_seconds)

    async def list_children(self, execution_id: str, *, principal: Principal) -> tuple[ExecutionView, ...]:
        return await self._service.list_children(execution_id, principal=principal)

    async def budget_usage(self, execution_id: str, *, principal: Principal) -> BudgetUsage | None:
        return await self._service.budget_usage(execution_id, principal=principal)

    async def cancel(self, execution_id: str, request: CancelExecutionRequest) -> CancelExecutionResult:
        return await self._service.cancel(execution_id, request)

    async def acquire_dependency_hold(self, execution_id: str, *, tenant_id: str, hold_id: str) -> bool:
        return await self._service.acquire_dependency_hold(execution_id, tenant_id=tenant_id, hold_id=hold_id)

    async def release_dependency_hold(self, execution_id: str, *, tenant_id: str, hold_id: str) -> None:
        await self._service.release_dependency_hold(execution_id, tenant_id=tenant_id, hold_id=hold_id)

    async def request_terminal_handoff(
        self, execution_id: str, *, tenant_id: str, terminal_commit: bool = False,
    ) -> None:
        await self._service.request_terminal_handoff(
            execution_id, tenant_id=tenant_id, terminal_commit=terminal_commit,
        )

    def _history_reader(self) -> ExecutionHistoryService:
        history = self._operations.history
        if history is None:
            raise AIError(ErrorCode.BINDING_NOT_REGISTERED, safe_details={})
        return history

    async def capture_model_interaction_cutoffs(
        self, execution_id: str, *, principal: Principal,
    ) -> ModelInteractionReadBoundary:
        return await self._history_reader().capture_model_interaction_cutoffs(execution_id, principal=principal)

    async def read_model_interaction_updates(
        self, execution_id: str, *, principal: Principal,
        after_cutoffs: tuple[UsageReadCutoff, ...] = (), limit: int = 200,
    ) -> tuple[ModelInteractionReadBoundary, tuple[ModelInteractionItem, ...]]:
        return await self._history_reader().read_model_interaction_updates(
            execution_id, principal=principal, after_cutoffs=after_cutoffs, limit=limit,
        )

    async def read_model_interaction_metadata(
        self, execution_id: str, *, principal: Principal, agent_run_seq: int,
        after_model_request_seq: int, through_model_request_seq: int, limit: int = 200,
    ) -> tuple[ModelInteractionItem, ...]:
        return await self._history_reader().read_model_interaction_metadata(
            execution_id, principal=principal, agent_run_seq=agent_run_seq,
            after_model_request_seq=after_model_request_seq, through_model_request_seq=through_model_request_seq,
            limit=limit,
        )

    async def subscribe_model_interactions(
        self, execution_id: str, *, principal: Principal,
    ) -> ModelInteractionSubscription | None:
        return await self._history_reader().subscribe_model_interactions(execution_id, principal=principal)

    async def _resolve_start_binding(
        self, output: "type[BaseModel] | OutputBinding | None", *, captured: bool,
    ) -> AgentBinding:
        if not captured and self.resolve_current is not None:
            agent_id = self.agent_id if self.compiled is None else self.compiled.spec.id
            if agent_id is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={})
            binding = await self.resolve_current(agent_id, self.derivations, output)
        else:
            compiled_agent = self.compiled
            if not captured:
                if compiled_agent is None:
                    raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={})
                binding = self._compiler.bind(compiled_agent, output=output)
            else:
                binding = (
                    await self.restore_binding(self.binding_contract)
                    if self.restore_binding is not None
                    else self._compiler.restore(self.binding_contract,
                                               model=None if compiled_agent is None else compiled_agent.model)
                )
                if output is not None:
                    output_binding = output if isinstance(output, OutputBinding) else bind_output(output)
                    binding = replace(
                        binding,
                        output_binding=output_binding,
                        binding_contract=replace(
                            binding.binding_contract,
                            output_mode=output_binding.mode,
                            output_schema=output_binding.schema_definition,
                        ),
                    )
            if not captured or self.restore_binding is None:
                binding = await self.resolve_binding(binding)
        return binding

    async def start(
        self,
        user_prompt: CanonicalUserInput,
        *,
        files: Sequence[str],
        output: "type[BaseModel] | OutputBinding | None",
        principal: "Principal | None",
        session_id: "str | None",
        idempotency_key: "str | None",
        mode: ExecutionMode,
        planning: "bool | None",
        thinking: "ThinkingValue | None",
        correlation: "Mapping[str, object] | None" = None,
        dependency_hold_id: "str | None" = None,
        requires_task_invocation_capture: bool = False,
        input_context: ExecutionInputContext | None = None,
        budget: RunBudget | None = None,
        budget_scope_id: str | None = None,
        tool_effects: ToolEffects = "live",
        session_context: SessionContext = "all",
        _resume: Callable[..., Awaitable[ExecutionHandle]] | None = None,
        task_invocation: TaskNodeInvocation | None = None,
        task_admission: TaskGraphAdmission | None = None,
    ) -> "Execution[AppT]":
        self._operations.ensure_open()
        normalize_session_context(session_context)
        if session_context != "all" and session_id is None:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"reason": "session_context_requires_session"})
        key = secrets.token_urlsafe(32) if idempotency_key is None else idempotency_key
        validate_execution_request_key(key)
        if input_context is not None and session_id is not None:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"reason": "imported_context_requires_new_execution"})
        resolved_principal = self.default_principal if principal is None else principal
        effective_correlation = overlay_correlation(self.correlation, correlation)
        resolved_files = normalize_input_files(files)
        captured = self.captured or requires_task_invocation_capture
        binding = await self._resolve_start_binding(output, captured=captured)
        compiled_agent = binding.compiled_agent
        resolved_mode, resolved_planning, resolved_thinking = resolve_execution_policy(
            mode=mode, planning=planning, thinking=thinking,
            default_planning=compiled_agent.spec.planning, default_thinking=compiled_agent.spec.thinking,
        )
        request = ExecutionRequest(
            user_prompt=user_prompt,
            principal=resolved_principal,
            idempotency_key=key,
            memory_scope=_memory_scope(compiled_agent) if input_context is None else None,
            mode=resolved_mode,
            planning=resolved_planning,
            thinking=resolved_thinking,
            correlation=effective_correlation,
            files=resolved_files,
            input_context=input_context,
            budget=budget,
            tool_effects=tool_effects,
            session_context=session_context,
        )
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
        if session_id is None:
            handle = await self._service.start(
                binding.binding_digest,
                request,
                dependency_hold_id=dependency_hold_id,
                budget_scope_id=budget_scope_id,
                requires_task_invocation_capture=requires_task_invocation_capture,
                binding_contract=binding.binding_contract,
                resolved_binding=binding,
            )
        else:
            handle = None
            if task_invocation is not None and task_admission is not None:
                handle = await self._service.start_task_session(
                    binding.binding_digest,
                    request,
                    session_id=session_id,
                    task_invocation=task_invocation,
                    task_admission=task_admission,
                    dependency_hold_id=dependency_hold_id,
                    binding_contract=binding.binding_contract,
                    resolved_binding=binding,
                    budget_scope_id=budget_scope_id,
                )
            if handle is None:
                if self._sessions is None:
                    raise AIError(
                        ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, "Use the native session API on this host",
                        safe_details={},
                    )
                resume_request = ResumeSessionRequest(
                    principal=resolved_principal,
                    user_prompt=request.user_prompt,
                    idempotency_key=request.idempotency_key,
                    memory_scope=request.memory_scope,
                    mode=request.mode,
                    planning=request.planning,
                    thinking=request.thinking,
                    correlation=effective_correlation,
                    files=request.files,
                    budget=request.budget,
                    tool_effects=request.tool_effects,
                    session_context=request.session_context,
                )
                handle = await (_resume or self._sessions.resume)(
                    compiled_agent.spec.id,
                    binding.binding_digest,
                    session_id,
                    resume_request,
                    binding_contract=binding.binding_contract,
                    resolved_binding=binding,
                    dependency_hold_id=dependency_hold_id,
                    budget_scope_id=budget_scope_id,
                    requires_task_invocation_capture=requires_task_invocation_capture,
                )
        _logger.info(
            "runtime execution admitted: execution=%s agent=%s session=%s "
            "mode=%s planning=%s thinking=%s",
            handle.execution_id,
            compiled_agent.spec.id,
            session_id,
            resolved_mode,
            resolved_planning,
            resolved_thinking,
        )
        return Execution(self._operations,
            handle.execution_id,
            resolved_principal,
            self.watch_tree,
            task_invocation_captured=handle.task_invocation_captured,
        )




def _memory_scope(compiled_agent: CompiledAgent) -> str | None:
    scopes = [
        capability.scope
        for contribution in compiled_agent.runtime_contributions
        for capability in runtime_feature_leaves(contribution.value)
        if isinstance(capability, MemoryCapability)
    ]
    if len(scopes) > 1:
        raise AIError(ErrorCode.CAPABILITY_CONFLICT, safe_details={})
    return scopes[0] if scopes else None


def resolve_execution_policy(
    *, mode: ExecutionMode, planning: bool | None, thinking: JsonValue,
    default_planning: bool, default_thinking: ThinkingValue,
) -> tuple[ExecutionMode, bool, ThinkingValue]:
    resolved_mode = normalize_execution_mode(mode)
    if planning is not None and not isinstance(planning, bool):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
    resolved_planning = default_planning if planning is None else planning
    return (resolved_mode, resolved_mode == "plan" or resolved_planning,
            default_thinking if thinking is None else normalize_thinking(thinking))


__all__ = ["AgentExecutionPort", "resolve_execution_policy"]
