#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent execution adapter for TaskGraph nodes."""

import asyncio
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from dataclasses import replace
from typing import TYPE_CHECKING, Generic, TypeVar

from linktools.core import environ

from pydantic import BaseModel

from ...agent import AgentBindingContract, OutputBinding, restore_output
from ...core import (
    ImmutableJsonMapping,
    ExecutionStatus,
    JsonValue,
    OperationKind,
    OperationLedgerInput,
    OperationLedgerRecord,
    OperationStatus,
    ResourceKind,
    TaskStatus,
    Principal,
    ThinkingValue,
    canonical_sha256,
    normalize_json_value,
    normalize_thinking,
    principal_identity_payload,
)
from ...errors import AIError, ErrorCode, durable_error_details
from ...task.deadlines import deadline_policy
from ...task import (
    AgentTaskNode,
    Task,
    TaskGraphAdmission,
    TaskNode,
    TaskNodeInvocation,
    TaskNodeRunControl,
    TaskNodeRunError,
    TaskNodeRunResult,
    TaskResultRef,
)
from ...inputs import decode_task_prompt_draft, merge_captured_input_files, task_prompt_draft
from ...execution import Execution, ExecutionInputContext, StoredUserInput
from ...persistence.codec import encode_domain
from ...inputs import (
    AgentTaskInput,
    AgentTaskInputContext,
    AgentTaskContextError,
)
from ...model import CanonicalUserInput, validate_user_input

if TYPE_CHECKING:
    from ...inputs import ExecutionInputMaterializer
    from ...runtime.agent_execution import AgentExecutionPort
    from ...core import RunBudget
    from ...task import RecoverGraphRequest, TaskNodeView
    from ...execution import ExecutionRecord, ExecutionView
    from ...persistence import Persistence
    from ...persistence.contracts import TaskAdmissionRepository, BudgetRepository
    from ._runner import TaskNodeExecutor


AppT = TypeVar("AppT")
_logger = environ.get_logger("ai.runtime.planner")
_DEADLINE_CANCEL_TIMEOUT_SECONDS = 5.0
_TRANSIENT_INPUT_CODES = frozenset({
    ErrorCode.STORAGE_UNAVAILABLE,
    ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
    ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
    ErrorCode.SERVICE_NOT_READY,
    ErrorCode.MODEL_RATE_LIMITED,
    ErrorCode.MODEL_TIMEOUT,
    ErrorCode.MODEL_UNAVAILABLE,
    ErrorCode.WAIT_TIMEOUT,
})


class AgentTaskRunner(Generic[AppT]):
    """TaskNodeRunner adapter that keeps Agent calls on their original execution producer."""

    def __init__(
        self,
        task: Task[AppT],
        *,
        port: "AgentExecutionPort[AppT]",
        persistence: "Persistence",
        task_admissions: "TaskAdmissionRepository | None",
        budgets: "BudgetRepository | None",
        materializer: "ExecutionInputMaterializer",
        node_executor: Callable[[], "TaskNodeExecutor[AppT]"],
        execution_ports: dict[str, "AgentExecutionPort[AppT]"],
    ) -> None:
        self.id = task.id
        self.revision = task.revision
        self._persistence_owner = persistence
        binding_contract = port.binding_contract
        spec = binding_contract.agent_spec
        self._agent_binding = binding_contract
        self._task_admissions = task_admissions
        self._budgets = budgets
        self._agent_id = spec.id
        self._agent_revision = spec.revision
        self.input_mode = "projected" if task.build_input is not None else "literal"
        self._planning_default = spec.planning
        self._thinking_default = spec.thinking
        self._binding_contract = ImmutableJsonMapping(binding_contract.to_payload())
        self._binding_digest = AgentBindingContract.from_payload(self._binding_contract).binding_digest
        self._build_input = task.build_input
        self.execution_port = port
        self._materializer = materializer
        self._node_executor = node_executor
        self._execution_ports = execution_ports

    @classmethod
    def from_task(
        cls,
        task: Task[AppT],
        *,
        persistence: "Persistence",
        task_admissions: "TaskAdmissionRepository | None",
        budgets: "BudgetRepository | None",
        materializer: "ExecutionInputMaterializer",
        node_executor: Callable[[], "TaskNodeExecutor[AppT]"],
        execution_ports: dict[str, "AgentExecutionPort[AppT]"],
    ) -> Task[AppT]:
        """Bind an Agent node without transferring its producer's ownership.

        The node executor is resolved lazily because it consumes these bound
        Task definitions during construction.
        """
        port = task.agent_execution
        if port is None:
            if isinstance(task.runner, AgentTaskRunner):
                task.runner.validate_binding(persistence, task)
            elif task.contract.get("type") == "agent":
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            return task
        port.validate_persistence(persistence)
        runner = cls(
            task, port=port, persistence=persistence, materializer=materializer,
            task_admissions=task_admissions, budgets=budgets,
            node_executor=node_executor, execution_ports=execution_ports,
        )
        binding_contract = runner._agent_binding
        input_mode = runner.input_mode
        contract: dict[str, JsonValue] = {
            "version": 1,
            "type": "agent",
            "effect_policy": "none",
            "output_contract": {"kind": "json"},
            "reconcile": False,
            "config": {
                "agent_id": runner._agent_id,
                "agent_revision": runner._agent_revision,
                "binding_contract": binding_contract.to_payload(),
                "input_mode": input_mode,
            },
        }
        if dict(task.contract) != contract:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        return Task.from_runner(
            task.id,
            runner,
            revision=task.revision,
            contract=contract,
        )


    async def _start_execution(
        self,
        invocation: TaskNodeInvocation,
        prompt: CanonicalUserInput,
        *,
        files: Sequence[str],
        session_id: str | None,
        planning: bool,
        thinking: ThinkingValue,
        idempotency_key: str,
        dependency_hold_id: str,
        admission: TaskGraphAdmission | None = None,
    ) -> "Execution[AppT]":
        output_type: type[BaseModel] | OutputBinding | None = (
            invocation.node.output_type
        )
        if output_type is None and invocation.node.output_contract is not None:
            output_contract = invocation.node.output_contract
            mode = output_contract.get("mode")
            schema = output_contract.get("schema")
            if mode is not None and schema is not None:
                output_type = restore_output(mode, schema)
        if not isinstance(output_type, OutputBinding) and (
            not isinstance(output_type, type)
            or not issubclass(output_type, BaseModel)
        ):
            output_type = restore_output(self._agent_binding.output_mode, self._agent_binding.output_schema)
        if admission is None:
            admission = await self._read_admission(invocation)
        if admission.budget_scope_id is not None:
            if self._budgets is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            usage = await self._budgets.read(admission.budget_scope_id)
            if usage.limits != admission.budget:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "graph_start_execution", "reason": "execution_budget_limits_mismatch"},
                )
        execution = await self.execution_port.start(
            prompt,
            files=files,
            output=output_type,
            principal=invocation.principal,
            session_id=session_id,
            idempotency_key=idempotency_key,
            mode="run",
            planning=planning,
            thinking=thinking,
            correlation=invocation.correlation,
            dependency_hold_id=dependency_hold_id,
            budget_scope_id=admission.budget_scope_id,
            tool_effects=admission.tool_effects,
            requires_task_invocation_capture=True,
            task_invocation=invocation,
            task_admission=admission,
            input_context=None if invocation.node.input.get("capture_context") is None else ExecutionInputContext.from_payload(invocation.node.input["capture_context"]),
        )
        self._execution_ports[execution.execution_id] = self.execution_port
        return execution

    async def _read_admission(self, invocation: TaskNodeInvocation) -> TaskGraphAdmission:
        admissions = self._task_admissions
        if admissions is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        admission = await admissions.get(
            invocation.graph_id, tenant_id=invocation.principal.tenant_id,
        )
        if admission is None or admission.graph_id != invocation.graph_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_read_admission", "reason": "graph_admission_identity_mismatch"},
            )
        return admission

    async def _get_execution(
        self, execution_id: str,
        principal: Principal,
    ) -> "Execution[AppT]":
        self._execution_ports[execution_id] = self.execution_port
        return await self.execution_port.get(execution_id, principal)

    async def _acquire_execution_hold(
        self, execution_id: str,
        principal: Principal,
        hold_id: str,
    ) -> None:
        await self.execution_port.acquire_dependency_hold(
            execution_id,
            tenant_id=principal.tenant_id,
            hold_id=hold_id,
        )

    async def _store_prepared_prompt(
        self, value: CanonicalUserInput, *, files: Sequence[str], tenant_id: str,
    ) -> StoredUserInput:
        content = await self.execution_port.materialize_input(value, files)
        return await self._materializer.store(content, tenant_id=tenant_id)


    async def _inspect_execution(self, execution_id: str, principal: Principal) -> "ExecutionView":
        return await self.execution_port.inspect(execution_id, principal=principal)

    async def bind_existing_execution(self, execution_id: str, principal: Principal) -> None:
        await self._get_execution(execution_id, principal)

    async def resolve_recovery_binding(
        self, declaration: Mapping[str, JsonValue], *, node: TaskNode,
    ) -> AgentBindingContract:
        """Restore the Agent binding projected from the admitted Task declaration."""
        if self.execution_port is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        config = declaration.get("config")
        if not isinstance(config, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_resolve_recovery_binding", "reason": "recovery_binding_config_invalid"},
            )
        binding = AgentBindingContract.from_payload(config.get("binding_contract"))
        if node.output_contract is not None:
            try:
                output = restore_output(node.output_contract["mode"], node.output_contract["schema"])
            except (KeyError, TypeError, ValueError) as error:
                raise AIError(ErrorCode.OUTPUT_CONTRACT_INVALID) from error
            binding = replace(binding, output_mode=output.mode, output_schema=output.schema_definition)
        return await self.execution_port.resolve_contract(binding)

    async def recover_bound_execution(
        self,
        execution: "ExecutionRecord",
        *,
        graph_id: str,
        node: TaskNode,
        node_state: "TaskNodeView",
        request: "RecoverGraphRequest",
        budget_scope: "tuple[str, RunBudget] | None",
    ) -> bool:
        """Resume a bound producer unless live handoff or its deadline requires reattachment only."""
        tenant_id = request.principal.tenant_id
        port = self.execution_port
        assert port is not None
        if (
            node_state.status is TaskStatus.RECOVERY_REQUIRED
            and node_state.error_code == ErrorCode.STORAGE_RECOVERY_REQUIRED.value
            and node_state.error_origin == "execution"
            and node_state.safe_error_details.get("phase") == "task_invocation_capture_cancel"
            and execution.status is ExecutionStatus.STARTED
            and port.owns_execution(execution.execution_id, tenant_id=tenant_id)
        ):
            # Only an unfinished invocation-capture handoff may reattach its
            # live owner. Other explicit graph recovery still requires takeover.
            return False
        now = datetime.now(timezone.utc)
        deadline = AgentTaskRunner.deadline_policy(
            node, execution.started_at, budget_scope,
        )
        if deadline is not None and deadline[0] <= now:
            # Reattach the bound waiter to cancel/read back expired execution;
            # recovery must not dispatch another model or tool first.
            return False
        operation = OperationLedgerInput(
            operation_id=canonical_sha256({
                "action": "task.bound_execution.recover",
                "graph_operation_id": request.idempotency_key,
                "graph_id": graph_id,
                "node_id": node.node_id,
                "execution_id": execution.execution_id,
            }),
            tenant_id=tenant_id,
            resource_kind=ResourceKind.EXECUTION,
            resource_id=execution.execution_id,
            execution_id=execution.execution_id,
            operation_kind=OperationKind.EXECUTION_RECOVER,
            status=OperationStatus.RUNNING,
            request_digest=canonical_sha256({
                "action": "task.bound_execution.recover",
                "principal": principal_identity_payload(request.principal),
                "graph_id": graph_id,
                "node_id": node.node_id,
                "execution_id": execution.execution_id,
            }),
            result_ref=uuid.uuid4().hex,
            result_digest=None,
            error_code=None,
            compactable=False,
            created_at=now,
            updated_at=now,
        )
        await port.recover_bound_execution(execution, recovery_operation=operation)
        return True

    def validate_binding(self, persistence_owner: object, task: Task[AppT]) -> None:
        if persistence_owner is not self._persistence_owner:
            raise AIError(ErrorCode.RUNTIME_SERVICE_MISMATCH)
        expected_contract: dict[str, JsonValue] = {
            "version": 1,
            "type": "agent",
            "effect_policy": "none",
            "output_contract": {"kind": "json"},
            "reconcile": False,
            "config": {
                "agent_id": self._agent_id,
                "agent_revision": self._agent_revision,
                "binding_contract": dict(self._binding_contract),
                "input_mode": self.input_mode,
            },
        }
        if (
            task.runner is not self
            or task.id != self.id
            or task.revision != self.revision
            or dict(task.contract) != expected_contract
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

    def normalize(self, value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        task_input = AgentTaskInput.from_authoring(value)
        if self.input_mode == "literal" and task_input.stored_prompt is None:
            validate_user_input(task_input.prompt)
        normalized = dict(task_input)
        normalized["planning"] = (
            self._planning_default
            if task_input.planning is None
            else task_input.planning
        )
        normalized["thinking"] = (
            self._thinking_default
            if task_input.thinking is None
            else normalize_thinking(task_input.thinking)
        )
        return normalized

    def normalize_durable(
        self,
        value: Mapping[str, JsonValue],
    ) -> Mapping[str, JsonValue]:
        task_input = AgentTaskInput.from_mapping(value)
        if self.input_mode == "literal" and task_input.stored_prompt is None:
            validate_user_input(task_input.prompt)
        return dict(task_input)

    async def materialize_admission_input(
        self,
        node: TaskNode,
        *,
        tenant_id: str,
        contract: Mapping[str, JsonValue],
        materializer: "ExecutionInputMaterializer | None",
    ) -> TaskNode:
        """Freeze Agent input through its producer before graph execution starts."""
        port = self.execution_port
        if port is None:
            raise AIError(ErrorCode.BINDING_NOT_REGISTERED)
        if not isinstance(node, AgentTaskNode):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        task_input = AgentTaskInput.from_mapping(node.input)
        config = contract.get("config")
        input_mode = config.get("input_mode") if isinstance(config, Mapping) else None
        if task_input.stored_prompt is not None:
            return node
        if input_mode == "projected":
            if not task_input.files:
                return node
            if materializer is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            body = dict(task_input)
            body["files"] = list(await port.canonicalize_files(task_input.files))
        else:
            if not task_input.files and isinstance(task_input.prompt, str):
                return node
            if materializer is None:
                raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
            content = await port.materialize_input(task_input.prompt, task_input.files)
            stored = await materializer.store(content, tenant_id=tenant_id)
            body = dict(task_input)
            body["prompt"] = {
                "kind": "stored-user-content-v1",
                "intent": "task-admission",
                "source_intent_digest": node.prompt_intent_digest(),
                "value": encode_domain(stored),
            }
            _logger.info("task input resolved: node=%s", node.node_id)
        return AgentTaskNode.from_resolved(
            node.node_id,
            node.dependencies,
            task=node.task,
            input=body,
            budget_cost=node.budget_cost,
            expander=node.expander,
            input_refs=node.input_refs,
            input_capture=node.input_capture,
            original_input=node.original_input,
            timeout_seconds=node.timeout_seconds,
            max_attempts=node.max_attempts,
            retry_delay_seconds=node.retry_delay_seconds,
            output_contract=node.output_contract,
            effect_policy=node.effect_policy,
            reconcile=node.reconcile,
            dependency_policy=node.dependency_policy,
            failure_policy=node.failure_policy,
        )

    async def run(
        self,
        invocation: TaskNodeInvocation,
        *,
        control: TaskNodeRunControl,
        budget_scope: "tuple[str, RunBudget] | None" = None,
    ) -> TaskNodeRunResult:
        task_input = AgentTaskInput.from_mapping(invocation.node.input)
        files = task_input.files
        request_identity: str | None = None
        admission = None
        if self.input_mode == "literal" or invocation.node.input.get("capture_fixed_input") is True:
            if task_input.parameters:
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
            if task_input.stored_prompt is None:
                prompt = task_input.prompt
            else:
                if not isinstance(task_input.stored_prompt, StoredUserInput):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "graph_run", "reason": "captured_prompt_type_invalid"},
                    )
                prompt = await self._node_executor().restore_prepared_agent_prompt(task_input.stored_prompt)
                files = ()
            prompt = _append_captured_files(prompt, task_input)
        else:
            callback = self._build_input
            if callback is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "graph_run", "reason": "execution_handoff_callback_missing"},
                )
            input_identity = _agent_task_input_identity(
                invocation,
                task_input,
                task_id=self.id,
                task_revision=self.revision,
                binding_digest=self._binding_digest,
            )
            admission = await self._read_admission(invocation)
            prepared = await self._node_executor().get_prepared_agent_input(invocation, admission=admission)
            if prepared is not None and prepared.input_identity != input_identity:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "graph_run", "reason": "prepared_input_identity_mismatch"},
                )
            if invocation.execution_id is not None and prepared is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "graph_run", "reason": "bound_execution_prepared_input_missing"},
                )
            if prepared is not None:
                prompt = await self._node_executor().restore_prepared_agent_prompt(
                    prepared.stored_user_input
                )
                files = ()
                request_identity = prepared.request_identity
                expected_digest = _prepared_agent_input_digest(
                    prompt, prepared.stored_user_input
                )
                expected_identity = _agent_task_request_identity(
                    invocation,
                    task_input,
                    prompt,
                    expected_digest,
                    input_identity,
                    self.id,
                    self.revision,
                    self._binding_digest,
                )
                if (
                    expected_digest != prepared.final_input_digest
                    or expected_identity != prepared.request_identity
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "graph_run", "reason": "prepared_input_digest_or_request_mismatch"},
                    )
            else:
                context = AgentTaskInputContext(
                    invocation,
                    task_input,
                    lambda name: self._node_executor().read_input_result(invocation, name),
                    lambda name: self._node_executor().read_input_result_ref(invocation, name),
                )
                try:
                    projected = await callback(context)
                    prompt = validate_user_input(projected)
                except asyncio.CancelledError:
                    raise
                except AgentTaskContextError as error:
                    cause = error.__cause__
                    if isinstance(cause, AIError):
                        if cause.retryable and cause.code in _TRANSIENT_INPUT_CODES:
                            raise _input_projection_error(cause) from cause
                        raise cause
                    raise
                except AIError as error:
                    raise _input_projection_error(error) from error
                except Exception as error:  # noqa: BLE001
                    raise AIError(
                        ErrorCode.TASK_INPUT_PROJECTION_FAILED,
                        safe_details={
                            "phase": "task_input_projection",
                            "cause_type": type(error).__name__,
                        },
                    ) from error
                prompt = _append_captured_files(prompt, task_input)
                stored = await self._store_prepared_prompt(
                    prompt,
                    files=task_input.files,
                    tenant_id=invocation.principal.tenant_id,
                )
                prompt = await self._node_executor().restore_prepared_agent_prompt(stored)
                final_input_digest = _prepared_agent_input_digest(prompt, stored)
                request_identity = _agent_task_request_identity(
                    invocation,
                    task_input,
                    prompt,
                    final_input_digest,
                    input_identity,
                    self.id,
                    self.revision,
                    self._binding_digest,
                )
                prepared = await self._node_executor().publish_prepared_agent_input(
                    invocation,
                    admission=admission,
                    input_identity=input_identity,
                    source_refs=context.source_refs,
                    stored_user_input=stored,
                    final_input_digest=final_input_digest,
                    request_identity=request_identity,
                )
                if (
                    prepared.input_identity != input_identity
                    or prepared.final_input_digest != final_input_digest
                    or prepared.request_identity != request_identity
                ):
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "graph_run", "reason": "prepared_input_digest_or_request_mismatch"},
                    )
                prompt = await self._node_executor().restore_prepared_agent_prompt(
                    prepared.stored_user_input
                )
                files = ()

        planning = (
            self._planning_default
            if task_input.planning is None
            else task_input.planning
        )
        thinking = (
            self._thinking_default
            if task_input.thinking is None
            else normalize_thinking(task_input.thinking)
        )
        try:
            if request_identity is None:
                request_identity = canonical_sha256(
                    {
                        "version": 1,
                        "graph_id": invocation.graph_id,
                        "node_id": invocation.node.node_id,
                        "task_id": self.id,
                        "task_revision": self.revision,
                        "agent_binding_digest": self._binding_digest,
                        "principal": principal_identity_payload(invocation.principal),
                        "prompt": task_prompt_draft(prompt),
                        "parameters": dict(task_input.parameters),
                        "files": list(files),
                        "session_id": task_input.session_id,
                        "planning": planning,
                        "thinking": thinking,
                        "output_contract": _node_output_contract(invocation),
                    }
                )
        except (TypeError, ValueError) as error:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
        if request_identity is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_run", "reason": "request_identity_missing"},
            )
        execution, execution_id = await self._start_and_handoff(
            invocation,
            control,
            prompt,
            files=files,
            session_id=task_input.session_id,
            planning=planning,
            thinking=thinking,
            idempotency_key=request_identity,
            admission=admission,
        )
        result = await self._wait_execution(invocation, execution, execution_id, budget_scope)
        return _agent_task_result(result, execution_id)

    async def _start_and_handoff(
        self,
        invocation: TaskNodeInvocation,
        control: TaskNodeRunControl,
        prompt: CanonicalUserInput,
        *,
        files: tuple[str, ...],
        session_id: str | None,
        planning: bool,
        thinking: ThinkingValue,
        idempotency_key: str,
        admission: TaskGraphAdmission | None,
    ) -> tuple[object, str]:
        hold_id = f"task:{invocation.graph_id}:{invocation.node.node_id}"
        capture_confirmed = False
        linked_waiting = False
        if invocation.execution_id is None:
            execution = await self._start_execution(
                invocation,
                prompt,
                files=files,
                session_id=session_id,
                planning=planning,
                thinking=thinking,
                idempotency_key=idempotency_key,
                dependency_hold_id=hold_id,
                admission=admission,
            )
        else:
            lease = invocation.task_lease
            if lease is not None and lease.recovery_operation_id is not None:
                operation = await self._persistence_owner.task.operations.get(
                    lease.recovery_operation_id, tenant_id=lease.tenant_id,
                )
                if operation is None or lease.recovery_actor is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "graph_start_and_handoff", "reason": "recovery_operation_or_actor_missing"},
                    )
                capture_confirmed = await self.execution_port.recover_bound_graph_turn(
                    invocation.execution_id, task_invocation=invocation,
                    recovery_operation=operation, principal=lease.recovery_actor,
                )
                if not capture_confirmed:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"phase": "graph_execution_handoff", "reason": "bound_turn_recovery_unconfirmed"},
                    )
            elif session_id is not None and lease is not None:
                disposition = await self.execution_port.resume_bound_graph_turn(
                    invocation.execution_id, task_invocation=invocation,
                )
                capture_confirmed = disposition == "resumed"
                linked_waiting = disposition == "waiting"
            with self._node_executor().confirm_execution_result(invocation.execution_id):
                execution = await self._get_execution(
                    invocation.execution_id,
                    invocation.principal,
                )
        execution_id = getattr(execution, "execution_id", None)
        if not isinstance(execution_id, str) or not execution_id:
            raise AIError(
                ErrorCode.EXECUTION_START_UNKNOWN,
                safe_details={"phase": "graph_execution_handoff", "reason": "execution_handle_missing_id"},
            )
        if invocation.execution_id is not None:
            await self._acquire_execution_hold(
                execution_id,
                invocation.principal,
                hold_id,
            )
        current = control.execution_id
        if current is None:
            await control.bind_execution(execution_id)
        elif current != execution_id:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_start_and_handoff", "reason": "bound_execution_identity_mismatch"},
            )
        await control.handoff_execution(execution_id)
        capture_confirmed = capture_confirmed or (
            isinstance(execution, Execution) and execution.task_invocation_captured
        )
        if not capture_confirmed:
            await self._capture_invocation(execution, execution_id, invocation)
        if capture_confirmed or linked_waiting:
            await self.execution_port.reconcile_bound_graph_handoff(
                execution_id, principal=invocation.principal,
            )
        return execution, execution_id

    async def _capture_invocation(
        self, execution: object, execution_id: str, invocation: TaskNodeInvocation,
    ) -> None:
        try:
            await self.execution_port.record_invocation(execution_id, invocation)
        except BaseException:
            cleanup = asyncio.create_task(execution.cancel())
            interrupted = False
            try:
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        if cleanup.cancelled():
                            raise
                        interrupted = True
                cleanup.result()
            except BaseException as error:
                raise TaskNodeRunError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    execution_id,
                    safe_details={"phase": "task_invocation_capture_cancel"},
                ) from error
            if interrupted:
                raise asyncio.CancelledError
            raise

    async def wait_bound(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
        *,
        budget_scope: "tuple[str, RunBudget] | None" = None,
    ) -> TaskNodeRunResult:
        with self._node_executor().confirm_execution_result(execution_id):
            execution = await self._get_execution(execution_id, invocation.principal)
        await self._capture_invocation(execution, execution_id, invocation)
        result = await self._wait_execution(invocation, execution, execution_id, budget_scope)
        return _agent_task_result(result, execution_id)

    async def _wait_execution(
        self,
        invocation: TaskNodeInvocation,
        execution: object,
        execution_id: str,
        budget_scope: "tuple[str, RunBudget] | None",
    ) -> object:
        inspect = self._inspect_execution
        timeout = invocation.node.timeout_seconds
        view = None
        if timeout is not None:
            with self._node_executor().confirm_execution_result(execution_id):
                view = await inspect(execution_id, invocation.principal)
            if view.started_at is None:
                raise TaskNodeRunError(ErrorCode.STORAGE_RECOVERY_REQUIRED, execution_id)
        policy = self.deadline_policy(invocation.node, None if view is None else view.started_at, budget_scope)
        if policy is None:
            with self._node_executor().confirm_execution_result(execution_id):
                return (await execution.wait()).result
        deadline, code, details = policy
        if view is None:
            with self._node_executor().confirm_execution_result(execution_id):
                view = await inspect(execution_id, invocation.principal)
        result = None
        if view.terminal_at is None:
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
            if remaining > 0:
                try:
                    with self._node_executor().confirm_execution_result(execution_id):
                        result = (await execution.wait(timeout_seconds=remaining)).result
                except AIError as error:
                    if error.code not in {ErrorCode.WAIT_TIMEOUT, ErrorCode.EXECUTION_WAIT_TIMEOUT}:
                        raise
                with self._node_executor().confirm_execution_result(execution_id):
                    view = await inspect(execution_id, invocation.principal)
            if view.terminal_at is None:
                view = await self._cancel_expired_execution(invocation, execution, execution_id)
        if view.terminal_at is None:
            raise TaskNodeRunError(ErrorCode.STORAGE_RECOVERY_REQUIRED, execution_id)
        if view.terminal_at <= deadline:
            if result is None:
                with self._node_executor().confirm_execution_result(execution_id):
                    result = (await execution.wait()).result
            return result
        raise TaskNodeRunError(code, execution_id, error_origin="node", safe_details=details)

    deadline_policy = staticmethod(deadline_policy)

    async def _cancel_expired_execution(
        self,
        invocation: TaskNodeInvocation,
        execution: object,
        execution_id: str,
    ) -> "ExecutionView":
        async def settle() -> "ExecutionView":
            cancel_error: Exception | None = None
            try:
                await execution.cancel()
            except Exception as error:
                cancel_error = error
            inspect = self._inspect_execution
            try:
                view = await inspect(execution_id, invocation.principal)
                if view.status not in {
                    ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
                } or view.terminal_at is None:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"phase": "graph_execution_deadline", "reason": "terminal_execution_not_confirmed_after_cancellation"},
                    )
            except Exception as error:
                raise TaskNodeRunError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED, execution_id,
                    safe_details={"phase": "task_deadline_cancel"},
                ) from (cancel_error or error)
            return view

        cleanup = asyncio.create_task(settle())
        interrupted = False
        loop = asyncio.get_running_loop()
        settlement_deadline = loop.time() + _DEADLINE_CANCEL_TIMEOUT_SECONDS
        while not cleanup.done():
            remaining = settlement_deadline - loop.time()
            if remaining <= 0:
                # ExecutionService retains accepted cancellation independently of
                # this waiter. An unconfirmed readback must not become failure.
                cleanup.cancel()
                cleanup.add_done_callback(lambda task: None if task.cancelled() else task.exception())
                raise TaskNodeRunError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED, execution_id,
                    safe_details={"phase": "task_deadline_cancel", "reason": "settlement_timeout"},
                )
            try:
                await asyncio.wait({cleanup}, timeout=remaining)
            except asyncio.CancelledError:
                interrupted = True
        view = cleanup.result()
        if interrupted:
            raise asyncio.CancelledError
        return view

    async def supply_input(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
        value: JsonValue,
    ) -> TaskNodeRunResult:
        del invocation, execution_id, value
        raise AIError(ErrorCode.TASK_NOT_READY)

    async def resolve_effect(
        self,
        invocation: TaskNodeInvocation,
        execution_id: str,
        resolution: object,
    ) -> TaskNodeRunResult | None:
        del invocation, execution_id, resolution
        raise AIError(ErrorCode.TASK_NOT_READY)

    async def settle_bound_graph_cancel(
        self, invocation: TaskNodeInvocation, execution_id: str,
        authority: tuple[OperationLedgerRecord, Principal],
    ) -> bool:
        operation, actor = authority
        return await self.execution_port.settle_bound_graph_cancel(
            execution_id, node_id=invocation.node.node_id, operation=operation, principal=actor,
        )

    async def cancel(self, invocation: TaskNodeInvocation) -> None:
        execution_id = invocation.execution_id
        if execution_id is None:
            return
        execution = await self._get_execution(execution_id, invocation.principal)
        await execution.cancel()


def _input_projection_error(error: AIError) -> AIError:
    # Retryability alone does not establish that a callback failure is temporary:
    # owner, schema, authorization and integrity failures must remain terminal.
    return AIError(
        ErrorCode.TASK_INPUT_PROJECTION_FAILED,
        retryable=error.retryable and error.code in _TRANSIENT_INPUT_CODES,
        safe_details={
            "phase": "task_input_projection",
            "cause_code": error.code.value,
        },
    )


def _append_captured_files(prompt: CanonicalUserInput, task_input: AgentTaskInput) -> CanonicalUserInput:
    payload = task_input.get("capture_files")
    if payload is None:
        return prompt
    if not isinstance(payload, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "graph_append_captured_files", "reason": "captured_input_payload_not_mapping"},
        )
    files = decode_task_prompt_draft(payload)
    if isinstance(files, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "graph_append_captured_files", "reason": "captured_files_not_collection"},
        )
    return merge_captured_input_files(prompt, files)


def _node_output_contract(invocation: TaskNodeInvocation) -> dict[str, JsonValue] | None:
    value = invocation.node.output_contract
    return None if value is None else dict(value)


def _agent_task_input_identity(
    invocation: TaskNodeInvocation,
    task_input: AgentTaskInput,
    *,
    task_id: str,
    task_revision: int,
    binding_digest: str,
) -> str:
    try:
        return canonical_sha256(
            {
                "version": 1,
                "graph_id": invocation.graph_id,
                "node_id": invocation.node.node_id,
                "task_id": task_id,
                "task_revision": task_revision,
                "binding_digest": binding_digest,
                "principal": principal_identity_payload(invocation.principal),
                "input": dict(task_input.execution_payload()),
                "output_contract": _node_output_contract(invocation),
            }
        )
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "graph_agent_task_input_identity", "reason": "task_input_identity_encode_failed"},
        ) from error


def _prepared_agent_input_digest(
    prompt: CanonicalUserInput,
    stored: StoredUserInput,
) -> str:
    try:
        return canonical_sha256(
            {
                "prompt": task_prompt_draft(prompt),
                "stored_user_input": stored.digest,
            }
        )
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "graph_prepared_agent_input_digest", "reason": "prepared_input_digest_encode_failed"},
        ) from error


def _agent_task_request_identity(
    invocation: TaskNodeInvocation,
    task_input: AgentTaskInput,
    prompt: CanonicalUserInput,
    final_input_digest: str,
    input_identity: str,
    task_id: str,
    task_revision: int,
    binding_digest: str,
) -> str:
    try:
        return canonical_sha256(
            {
                "version": 1,
                "graph_id": invocation.graph_id,
                "node_id": invocation.node.node_id,
                "task_id": task_id,
                "task_revision": task_revision,
                "agent_binding_digest": binding_digest,
                "principal": principal_identity_payload(invocation.principal),
                "input_identity": input_identity,
                "prompt": task_prompt_draft(prompt),
                "files": list(task_input.files),
                "final_input_digest": final_input_digest,
                "session_id": task_input.session_id,
                "planning": task_input.planning,
                "thinking": task_input.thinking,
                "output_contract": _node_output_contract(invocation),
            }
        )
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "graph_agent_task_request_identity", "reason": "task_request_identity_encode_failed"},
        ) from error


def _agent_task_result(result: object, execution_id: str) -> TaskNodeRunResult:
    status = getattr(result, "status", None)
    output = getattr(result, "output", None)
    if status is not ExecutionStatus.SUCCEEDED:
        raw_code = getattr(result, "error_code", None)
        try:
            code = ErrorCode(raw_code) if isinstance(raw_code, str) else ErrorCode.TASK_NODE_FAILED
        except ValueError:
            code = ErrorCode.TASK_NODE_FAILED
        details = durable_error_details(
            code, phase="graph_agent_execution_readback", safe_details=getattr(result, "safe_error_details", None),
        )
        if not details and code is ErrorCode.TASK_NODE_FAILED:
            details = {"phase": "graph_agent_execution_readback", "reason": "execution_failure_reason_unavailable"}
        raise TaskNodeRunError(
            code, execution_id, safe_details=details,
            terminal_status=status if status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED} else None,
        )
    try:
        output = normalize_json_value(output)
    except (TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "graph_agent_task_result", "reason": "task_result_encode_failed"},
        ) from error
    return TaskNodeRunResult(canonical_sha256(output), execution_id)
