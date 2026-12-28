#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-owned one-level subagent dispatch and cancellation."""

import asyncio
from base64 import urlsafe_b64encode
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

from linktools.core import environ

from ..agent import AgentBinding, AgentBindingContract, AgentCatalog, AgentCompiler
from ..capability import (
    AgentResultCapability, AgentResultContext, SubagentCapability, SubagentDelegate, ToolCallFailed,
)
from ..core import (
    AuthorizationAction,
    ExecutionLineageKind,
    ExecutionMode,
    ExecutionStatus,
    JsonValue,
    Principal,
    canonical_json_bytes,
    canonical_sha256,
)
from ..errors import AIError, ErrorCode
from ..model import UserPromptInput, normalize_input_files
from ..persistence.contracts import ToolOperationRecord
from ..persistence.turns import SessionTurnKey, SqlSessionTurns
from ..persistence.repositories import ExecutionRepositoryImpl, ToolRepositoryImpl
from ..spec import RepositoryInstructions, SubagentRef
from ._execution import DefaultExecutionService
from ._handoff import execution_handoff_scope
from ._native_subagent import NativeSubagentAdmission
from ._tool_boundary import _ClaimedLeaf
from ..execution import CancelExecutionRequest, ExecutionRecord, ExecutionRequest, ExecutionResult

if TYPE_CHECKING:
    from ._agent_binding_resolver import _AgentBindingResolver
    from ._live_runtime_features import _LiveRuntimeFeatures

_logger = environ.get_logger("ai.runtime.subagent")


def _copy_background_failure(failure: AIError) -> AIError:
    return AIError(
        failure.code,
        str(failure),
        category=failure.category,
        retryable=failure.retryable,
        operation_id=failure.operation_id,
        safe_details=failure.safe_details,
        diagnostics=failure.diagnostics,
    )


def _delegation_prompt(task: str, input: Mapping[str, JsonValue] | None) -> str | tuple[str, str]:
    if input is None:
        return task
    return task, "Subagent input (JSON):\n" + canonical_json_bytes(dict(input)).decode("utf-8")


def _child_request(
    binding: AgentBindingContract, *, principal: Principal, idempotency_key: str,
    mode: ExecutionMode, memory_scope: str | None, user_prompt: UserPromptInput, files: tuple[str, ...],
) -> ExecutionRequest:
    spec = binding.agent_spec
    return ExecutionRequest(
        user_prompt=user_prompt, principal=principal, idempotency_key=idempotency_key,
        memory_scope=memory_scope, mode=mode, planning=mode == "plan" or spec.planning,
        thinking=spec.thinking, files=files,
    )


def _typed_child_bindings(binding: AgentBindingContract) -> dict[str, AgentBindingContract]:
    return {
        SubagentCapability.dedicated_tool_name(child.agent_spec.id): child
        for child in binding.subagent_bindings
        if child.agent_spec.input_schema is not None
    }


def _delegation_tool_names(binding: AgentBindingContract) -> frozenset[str]:
    # The established receipt still recognizes generic calls admitted before a restart.
    return frozenset(("delegate_task", *_typed_child_bindings(binding)))


def _inherited_child_contract(parent: AgentBindingContract) -> AgentBindingContract:
    return replace(parent, subagents=(), subagent_bindings=())


def _inherited_child_binding(parent: AgentBinding) -> AgentBinding:
    return replace(
        parent,
        compiled_agent=replace(parent.compiled_agent, selected_subagents=()),
        binding_contract=_inherited_child_contract(parent.binding_contract),
    )


class _ChildExecutionObserver(Protocol):
    def publish(self, parent_execution_id: str, child_execution_id: str) -> None: ...


class _ReadRecordedData(Protocol):
    async def __call__(
        self, *, principal: Principal, parent_execution_id: str, invocation_id: str,
        execution_id: str, execution_status: ExecutionStatus,
        root_execution_id: str | None, binding: AgentBindingContract | None,
        child_record: ExecutionRecord | None,
    ) -> dict[str, JsonValue] | None: ...


class _SubagentResultReader:
    """Project a child's committed result through its selected binding."""

    def __init__(
        self, execution: DefaultExecutionService, binding_resolver: "_AgentBindingResolver",
        live_features: "_LiveRuntimeFeatures",
    ) -> None:
        self._execution = execution
        self._binding_resolver = binding_resolver
        self._live_features = live_features

    async def __call__(
        self, *, principal: Principal, parent_execution_id: str, invocation_id: str,
        execution_id: str, execution_status: ExecutionStatus, root_execution_id: str | None,
        binding: AgentBindingContract | None = None, child_record: ExecutionRecord | None = None,
    ) -> dict[str, JsonValue] | None:
        if binding is None:
            return None
        fields = [name for name, rule in binding.agent_spec.record.items()
                  if execution_status.value.lower() in rule.return_on]
        projectors = (
            self._live_features.source.agent_result_capabilities(binding.selected)
            if self._live_features.source is not None and binding.selected else ()
        )
        if not fields and projectors == ():
            return None
        try:
            child = child_record
            if child is None:
                child = await self._execution.load_authorized(execution_id, principal, AuthorizationAction.EXECUTION_READ)
            if (
                child.execution_id != execution_id or child.status is not execution_status
                or child.lineage_kind is not ExecutionLineageKind.SUBAGENT
                or child.parent_execution_id != parent_execution_id or child.parent_invocation_id != invocation_id
                or child.root_execution_id != root_execution_id
                or (child.principal_id, child.principal_kind) != (principal.principal_id, principal.kind)
                or child.binding_digest != binding.binding_digest
            ):
                return {"data": None}
            data = None
            if fields:
                values = child.recorded_data
                if values is None:
                    restored = await self._binding_resolver.restore(binding)
                    if restored.recording is not None:
                        values = restored.recording.initial()
                if values is not None:
                    data = {name: values[name] for name in fields}
        except AIError:
            return {"data": None}
        try:
            if projectors is None:
                raise AIError(ErrorCode.AGENT_BINDING_UNAVAILABLE)
            if projectors:
                data = await AgentResultCapability.project(
                    projectors, AgentResultContext(execution_id, principal.tenant_id, execution_status, data),
                )
            return {"data": data if data is not None and len(canonical_json_bytes(data)) <= 16_384 else None}
        except AIError as error:
            _logger.warning("Agent result data unavailable: execution=%s code=%s", execution_id, error.code.value)
            return {"data": None}


class SubagentDispatcher:
    """Compile and run one-level child executions for a root execution."""

    def __init__(
        self,
        catalog: AgentCatalog,
        compiler: AgentCompiler,
        execution: DefaultExecutionService,
        child_observer: _ChildExecutionObserver | None = None,
        restore_binding: Callable[[AgentBindingContract], Awaitable[AgentBinding]] | None = None,
        *,
        read_recorded_data: _ReadRecordedData | None = None,
    ) -> None:
        self._catalog = catalog
        self._compiler = compiler
        self._restore_binding = restore_binding
        self._execution = execution
        self._child_observer = child_observer
        self._read_recorded_data = read_recorded_data
        self._detached_tasks: set[asyncio.Task[object]] = set()
        self._background_failures: dict[str, AIError] = {}

    @property
    def pending_background_tasks(self) -> tuple[asyncio.Task[object], ...]:
        return tuple(task for task in self._detached_tasks if not task.done())

    @property
    def background_failure(self) -> "AIError | None":
        if not self._background_failures:
            return None
        return _copy_background_failure(next(iter(self._background_failures.values())))

    def descriptions_for(
        self,
        refs: "tuple[SubagentRef, ...]",
    ) -> "dict[str, str | None]":
        descriptions: dict[str, str | None] = {}
        for ref in refs:
            if ref.description is not None:
                descriptions[ref.id] = ref.description
        return descriptions

    def delegate_for(
        self,
        *,
        parent_execution_id: str,
        parent_producer_generation: int,
        root_execution_id: str,
        memory_scope: "str | None",
        principal: Principal,
        refs: "tuple[SubagentRef, ...]",
        binding: AgentBinding,
        mode: ExecutionMode,
        require_frozen_bindings: bool = False,
    ) -> SubagentDelegate:
        contract = binding.binding_contract
        allowed = {ref.id: ref for ref in refs}
        if len(allowed) != len(refs):
            raise AIError(ErrorCode.CAPABILITY_CONFLICT)
        frozen_children = contract.subagent_binding_map
        if require_frozen_bindings and set(frozen_children) != set(allowed):
            missing = tuple(sorted(set(allowed).difference(frozen_children)))
            raise AIError(
                ErrorCode.CAPABILITY_REQUIRED_MISSING,
                safe_details={
                    "kind": "subagent_binding",
                    "agent_ids": list(missing),
                },
            )
        if frozen_children and set(frozen_children) != set(allowed):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "subagent_projection", "reason": "configured_child_set_mismatch"},
            )

        async def dispatch(
            ref: SubagentRef,
            task: str,
            *,
            files: tuple[str, ...],
            invocation_id: str,
            input: Mapping[str, JsonValue] | None = None,
        ) -> "dict[str, JsonValue]":
            inherited = bool(allowed) and ref.id == contract.agent_spec.id
            if not inherited and allowed.get(ref.id) != ref:
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID)
            return await self.dispatch(
                parent_execution_id=parent_execution_id,
                parent_producer_generation=parent_producer_generation,
                root_execution_id=root_execution_id,
                memory_scope=memory_scope,
                principal=principal,
                ref=ref,
                frozen_binding=frozen_children.get(ref.id),
                resolved_binding=_inherited_child_binding(binding) if inherited else None,
                mode=mode,
                user_prompt=_delegation_prompt(task, input),
                files=files,
                invocation_id=invocation_id,
            )

        return dispatch

    async def recover_native_result(
        self, *, key: SessionTurnKey, original: ToolOperationRecord, args: Mapping[str, JsonValue],
        principal: Principal, binding: AgentBindingContract, mode: ExecutionMode, timeout_seconds: float,
        reserved: NativeSubagentAdmission | None = None,
    ) -> tuple[ExecutionRecord, dict[str, JsonValue] | ToolCallFailed]:
        """Project a previously established terminal child into its original tool result."""
        task = args.get("task")
        if not isinstance(task, str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "subagent_recovery", "reason": "saved_task_not_text"},
            )
        if original.tool_name == "delegate_task":
            # Only stored calls can predate the model-facing id field.
            agent_id = args.get("id", args.get("subagent_id"))
            if agent_id is not None and not isinstance(agent_id, str):
                raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR)
            frozen = (_inherited_child_contract(binding) if agent_id is None and binding.subagents
                      else binding.subagent_binding_map.get(agent_id) if agent_id is not None else None)
            input = None
            if frozen is not None and frozen.agent_spec.input_schema is not None:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        else:
            frozen = _typed_child_bindings(binding).get(original.tool_name)
            input = {name: value for name, value in args.items() if name not in {"task", "files"}}
        if frozen is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "subagent_recovery", "reason": "frozen_child_binding_missing"},
            )
        agent_id = frozen.agent_spec.id
        invocation_id = original.tool_call_id
        child_mode = "plan" if mode == "plan" else "run"
        request = _child_request(
            frozen, principal=principal, idempotency_key=_child_request_key(key.turn_id, invocation_id),
            mode=child_mode, memory_scope=None, user_prompt=_delegation_prompt(task.strip(), input),
            files=normalize_input_files(args.get("files", ())),
        )
        child = await self._execution._load_native_child(
            request, frozen.binding_digest, parent_execution_id=key.turn_id, invocation_id=invocation_id,
        )
        if (child.lineage_kind is not ExecutionLineageKind.SUBAGENT
                or (child.parent_execution_id, child.root_execution_id, child.parent_invocation_id)
                   != (key.turn_id, key.turn_id, invocation_id)
                or (child.principal_id, child.principal_kind) != (principal.principal_id, principal.kind)
                or child.binding_digest != frozen.binding_digest
                or child.mode != child_mode):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        child, result = await self._execution._wait_native_child_result(
            child, key=key, principal=principal, original=original, timeout_seconds=timeout_seconds, reserved=reserved,
        )
        try:
            return child, await self._format_child_result(
                result, agent_id, principal=principal, parent_execution_id=key.turn_id,
                invocation_id=invocation_id, root_execution_id=key.turn_id,
                binding=frozen, child_record=child,
            )
        except ToolCallFailed as error:
            return child, error

    def claimed_native_leaf(
        self, *, turns: SqlSessionTurns, key: SessionTurnKey, generation: int,
        tools: ToolRepositoryImpl, principal: Principal, binding: AgentBinding,
        capability: SubagentCapability, mode: ExecutionMode,
        instructions: Callable[[], RepositoryInstructions | None],
    ) -> _ClaimedLeaf:
        """Bind only the configured native delegate to fresh leaf authority."""
        contract = binding.binding_contract
        frozen = contract.subagent_binding_map

        async def invoke(decision, call, args, context):
            if (call.tool_name not in capability.delegation_tool_names or call.tool_call_id != context.tool_call_id
                    or context.deps.execution_id != key.turn_id or context.deps.principal != principal):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            proof = NativeSubagentAdmission(
                turns, key, generation, tools, decision, call.tool_call_id, principal,
                tool_name=call.tool_name, instructions=instructions(),
            )

            async def launch(
                ref: SubagentRef, task: str, *, files: tuple[str, ...], invocation_id: str,
                input: Mapping[str, JsonValue] | None = None,
            ) -> dict[str, JsonValue]:
                inherited = bool(contract.subagents) and ref.id == contract.agent_spec.id
                child_binding = frozen.get(ref.id)
                if not inherited and child_binding is None:
                    raise AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "subagent_launch", "reason": "child_binding_missing"},
                    )
                return await self.dispatch(
                    parent_execution_id=key.turn_id, parent_producer_generation=generation,
                    root_execution_id=key.turn_id, memory_scope=context.deps.memory_scope,
                    principal=principal, ref=ref, frozen_binding=child_binding,
                    resolved_binding=_inherited_child_binding(binding) if inherited else None,
                    mode=mode, user_prompt=_delegation_prompt(task, input), files=files, invocation_id=invocation_id,
                    _native_parent=proof,
                )

            return await capability.invoke_named_tool(
                call.tool_name, args,
                invocation_id=call.tool_call_id, delegate=launch,
            )

        return invoke

    async def dispatch(
        self,
        *,
        parent_execution_id: str,
        parent_producer_generation: int,
        root_execution_id: str,
        memory_scope: "str | None",
        principal: Principal,
        ref: SubagentRef,
        frozen_binding: "AgentBindingContract | None" = None,
        resolved_binding: AgentBinding | None = None,
        mode: ExecutionMode,
        user_prompt: UserPromptInput,
        files: Sequence[str] = (),
        invocation_id: str,
        _native_parent: NativeSubagentAdmission | None = None,
    ) -> "dict[str, JsonValue]":
        if not isinstance(ref, SubagentRef):
            raise TypeError("ref must be SubagentRef")
        if not isinstance(invocation_id, str) or not invocation_id.strip():
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        if not isinstance(files, Sequence) or isinstance(
            files,
            (str, bytes, bytearray),
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        files = tuple(files)
        if any(
            not isinstance(path, str) or not path for path in files
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        child_mode: ExecutionMode = "plan" if mode == "plan" else "run"
        idempotency_key = _child_request_key(parent_execution_id, invocation_id)
        admitted_binding: AgentBindingContract | None = None

        def capture_binding(value: AgentBindingContract) -> None:
            nonlocal admitted_binding
            admitted_binding = value

        child = await self._dispatch(
            parent_execution_id=parent_execution_id,
            parent_producer_generation=parent_producer_generation,
            root_execution_id=root_execution_id,
            memory_scope=memory_scope,
            principal=principal,
            ref=ref,
            frozen_binding=frozen_binding,
            resolved_binding=resolved_binding,
            child_mode=child_mode,
            user_prompt=user_prompt,
            files=files,
            idempotency_key=idempotency_key,
            invocation_id=invocation_id,
            _native_parent=_native_parent,
            capture_binding=capture_binding if self._read_recorded_data is not None else None,
        )
        if self._child_observer is not None:
            self._child_observer.publish(parent_execution_id, child.execution_id)
        return await self._wait_child(
            child.execution_id,
            parent_execution_id=parent_execution_id,
            principal=principal,
            ref=ref,
            invocation_id=invocation_id,
            native=_native_parent is not None,
            root_execution_id=root_execution_id, binding=admitted_binding,
        )

    async def _dispatch(
        self,
        *,
        parent_execution_id: str,
        parent_producer_generation: int,
        root_execution_id: str,
        memory_scope: "str | None",
        principal: Principal,
        ref: SubagentRef,
        frozen_binding: "AgentBindingContract | None",
        resolved_binding: AgentBinding | None,
        child_mode: ExecutionMode,
        user_prompt: UserPromptInput,
        files: tuple[str, ...],
        idempotency_key: str,
        invocation_id: str,
        _native_parent: NativeSubagentAdmission | None = None,
        capture_binding: Callable[[AgentBindingContract], None] | None = None,
    ):
        if _native_parent is None:
            child = await self._execution.replay_subagent(
                agent_id=ref.id,
                user_prompt=user_prompt,
                files=files,
                principal=principal,
                idempotency_key=idempotency_key,
                memory_scope=memory_scope,
                mode=child_mode,
                parent_execution_id=parent_execution_id,
                parent_producer_generation=parent_producer_generation,
                root_execution_id=root_execution_id,
                parent_invocation_id=invocation_id, capture_binding=capture_binding,
            )
            if child is not None:
                return child
        if resolved_binding is not None:
            child_binding = resolved_binding
        elif frozen_binding is None:
            child_binding = self._compiler.bind_subagent(self._catalog.root_agent(ref.id))
        else:
            if frozen_binding.agent_spec.id != ref.id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "subagent_dispatch", "reason": "frozen_child_agent_mismatch"},
                )
            child_binding = (self._compiler.restore(frozen_binding) if self._restore_binding is None
                             else await self._restore_binding(frozen_binding))
        request = _child_request(
            child_binding.binding_contract, principal=principal, idempotency_key=idempotency_key,
            mode=child_mode, memory_scope=memory_scope, user_prompt=user_prompt, files=files,
        )
        try:
            child = await self._execution.start_subagent(
                child_binding.binding_digest,
                request,
                parent_execution_id=parent_execution_id,
                parent_producer_generation=parent_producer_generation,
                root_execution_id=root_execution_id,
                parent_invocation_id=invocation_id,
                binding_contract=child_binding.binding_contract,
                resolved_binding=child_binding,
                _native_parent=_native_parent,
            )
            if capture_binding is not None:
                capture_binding(child_binding.binding_contract)
            return child
        except AIError as error:
            if _native_parent is not None or error.code is not ErrorCode.IDEMPOTENCY_CONFLICT:
                raise
        replay = await self._execution.replay_subagent(
            agent_id=ref.id,
            user_prompt=user_prompt,
            files=files,
            principal=principal,
            idempotency_key=idempotency_key,
            memory_scope=memory_scope,
            mode=child_mode,
            parent_execution_id=parent_execution_id,
            parent_producer_generation=parent_producer_generation,
            root_execution_id=root_execution_id,
            parent_invocation_id=invocation_id, capture_binding=capture_binding,
        )
        if replay is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "subagent_replay", "reason": "child_execution_missing"},
            )
        return replay

    async def _wait_child(
        self,
        execution_id: str,
        *,
        parent_execution_id: str,
        principal: Principal,
        ref: SubagentRef,
        invocation_id: str,
        native: bool = False,
        root_execution_id: str | None = None,
        binding: AgentBindingContract | None = None,
    ) -> "dict[str, JsonValue]":
        scope = execution_handoff_scope.get()
        waiter = asyncio.current_task()
        if scope is not None and waiter is not None:
            scope.register_child_wait(waiter)
        try:
            result = await self._execution.wait(
                execution_id,
                principal=principal,
            )
        except BaseException as primary:  # noqa: BLE001
            if native:
                # The native lifecycle handles explicit parent cancellation.
                # Dropping a wait (including during handoff) cannot cancel a child.
                raise
            if (isinstance(primary, AIError)
                    and primary.safe_details.get("phase") == "turn_owner_lost"):
                # Losing an observer/worker is not authorization to cancel the
                # logical child, which a new parent may explicitly resume.
                raise
            if (
                scope is not None
                and scope.stopping
                and not scope.cancelled
            ):
                # Worker handoff abandons this observer, not the logical child.
                if isinstance(primary, asyncio.CancelledError):
                    raise
                # A failed storage rollback may replace the interruption with its own exception.
                if (
                    isinstance(primary, Exception)
                    and waiter is not None and waiter.cancelling()
                    and isinstance(primary.__cause__ or primary.__context__, asyncio.CancelledError)
                ):
                    raise asyncio.CancelledError from primary
            cleanup = asyncio.create_task(
                self.cancel_child(
                    execution_id,
                    parent_execution_id=parent_execution_id,
                    principal=principal,
                ),
                name=f"ai-subagent-cleanup-{execution_id}",
            )
            if isinstance(primary, asyncio.CancelledError):
                self._detach(
                    cast("asyncio.Task[object]", cleanup),
                    "subagent child cleanup",
                )
                raise
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                self._detach(
                    cast("asyncio.Task[object]", cleanup),
                    "subagent child cleanup",
                )
                raise
            except BaseException:  # noqa: BLE001
                _logger.exception(
                    "subagent child cleanup failed: execution=%s",
                    execution_id,
                )
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "subagent_cleanup", "reason": "child_cleanup_not_confirmed"},
                ) from primary
            raise
        finally:
            if scope is not None and waiter is not None:
                scope.unregister_child_wait(waiter)
        self._background_failures.pop(execution_id, None)
        return await self._format_child_result(
            result, ref.id, principal=principal, parent_execution_id=parent_execution_id,
            invocation_id=invocation_id, root_execution_id=root_execution_id, binding=binding,
        )

    async def _format_child_result(
        self, result: ExecutionResult, agent_id: str, *, principal: Principal,
        parent_execution_id: str, invocation_id: str,
        root_execution_id: str | None = None, binding: AgentBindingContract | None = None,
        child_record: ExecutionRecord | None = None,
    ) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "execution_id": result.execution_id,
            "status": result.status.value,
            "error_code": result.error_code,
        }
        recorded = None
        if result.status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED} and self._read_recorded_data is not None:
            recorded = await self._read_recorded_data(
                principal=principal, parent_execution_id=parent_execution_id, invocation_id=invocation_id,
                execution_id=result.execution_id, execution_status=result.status,
                root_execution_id=root_execution_id, binding=binding, child_record=child_record,
            )
            if recorded is not None and "data" in recorded:
                payload["data"] = recorded["data"]
        if result.status is ExecutionStatus.SUCCEEDED:
            payload["output"] = result.output
            payload["safe_error_details"] = dict(result.safe_error_details)
            return payload
        if result.status in {ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
            error = AIError(ErrorCode.TOOL_EXECUTION_FAILED, safe_details={
                "status": result.status.value, "error_code": result.error_code, "subagent_id": agent_id,
                "safe_error_details": dict(result.safe_error_details),
            })
            raise ToolCallFailed(
                SubagentCapability.format_failure(error, subagent_id=agent_id, recorded_data="data" in payload),
                details=payload,
            ) from error
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "subagent_result", "reason": "unexpected_child_execution_status"},
        )

    async def cancel_native_children(
        self, repository: ExecutionRepositoryImpl, key: SessionTurnKey, admitted: Principal, actor: Principal,
    ) -> frozenset[str]:
        """Drain durable children after the authorized native turn enters cancelling."""
        if admitted.tenant_id != actor.tenant_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        children = await repository.list_children(key.turn_id, tenant_id=admitted.tenant_id)
        if any(
            child.lineage_kind is not ExecutionLineageKind.SUBAGENT
            or child.parent_execution_id != key.turn_id
            or child.root_execution_id != key.turn_id
            or child.principal_id != admitted.principal_id
            or child.principal_kind != admitted.kind
            for child in children
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        for child in sorted(children, key=lambda value: value.execution_id):
            if child.status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
                self._background_failures.pop(child.execution_id, None)
            else:
                await self.cancel_child(child.execution_id, parent_execution_id=key.turn_id, principal=actor)
        return frozenset(child.parent_invocation_id for child in children if child.parent_invocation_id is not None)

    async def cancel_children(
        self,
        parent_execution_id: str,
        principal: Principal,
    ) -> None:
        children = await self._execution.list_children(
            parent_execution_id,
            principal=principal,
        )
        for child in sorted(children, key=lambda value: value.execution_id):
            if child.status in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                self._background_failures.pop(child.execution_id, None)
                continue
            await self.cancel_child(
                child.execution_id,
                parent_execution_id=parent_execution_id,
                principal=principal,
            )

    async def cancel_child(
        self,
        execution_id: str,
        *,
        parent_execution_id: str,
        principal: Principal,
    ) -> None:
        try:
            current = await self._execution.inspect(execution_id, principal=principal)
        except AIError as error:
            if error.safe_details.get("phase") != "turn_owner_lost":
                raise
            # A failed worker observer must not block explicit source cancellation.
        else:
            if current.status in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                self._background_failures.pop(execution_id, None)
                return
        digest = canonical_sha256({
            "version": 1,
            "parent_execution_id": parent_execution_id,
            "child_execution_id": execution_id,
        })
        cancel_key = urlsafe_b64encode(bytes.fromhex(digest)).rstrip(b"=").decode("ascii")
        request = CancelExecutionRequest(
            principal=principal, idempotency_key="subagent-cancel:" + cancel_key, force=True,
        )
        task = asyncio.create_task(
            self._cancel_child_operation(
                execution_id,
                request,
                principal,
            ),
            name=f"ai-subagent-cancel-{execution_id}",
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
                except BaseException as error:  # noqa: BLE001
                    _logger.warning(
                        "subagent cancellation failed after caller cancellation: "
                        "execution=%s error=%s",
                        execution_id,
                        type(error).__name__,
                    )
            else:
                self._detach(
                    cast("asyncio.Task[object]", task),
                    "subagent cancellation",
                )
            raise
        except AIError:
            raise
        except BaseException as error:  # noqa: BLE001
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "subagent_cleanup", "reason": "child_wait_failed"},
            ) from error

    async def _cancel_child_operation(
        self,
        execution_id: str,
        request: CancelExecutionRequest,
        principal: Principal,
    ) -> None:
        try:
            try:
                result = await self._execution.cancel(execution_id, request)
            except asyncio.CancelledError:
                raise
            except AIError:
                raise
            except BaseException as error:  # noqa: BLE001
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "subagent_cleanup", "reason": "child_cancel_failed"},
                ) from error
            if not result.cancelled:
                current = await self._execution.inspect(
                    execution_id,
                    principal=principal,
                )
                if current.status not in {
                    ExecutionStatus.SUCCEEDED,
                    ExecutionStatus.FAILED,
                    ExecutionStatus.CANCELLED,
                }:
                    raise AIError(
                        ErrorCode.STORAGE_RECOVERY_REQUIRED,
                        safe_details={"phase": "subagent_cleanup", "reason": "child_cancel_not_confirmed"},
                    )
            current = await self._execution.inspect(
                execution_id,
                principal=principal,
            )
            if current.status not in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"phase": "subagent_cleanup", "reason": "child_still_nonterminal"},
                )
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # noqa: BLE001
            failure = self._record_background_failure(
                execution_id,
                error,
                phase="subagent_cancel_cleanup",
            )
            raise failure from error
        self._background_failures.pop(execution_id, None)

    def _record_background_failure(
        self,
        execution_id: str,
        error: BaseException,
        *,
        phase: str,
    ) -> AIError:
        details = dict(error.safe_details) if isinstance(error, AIError) else {}
        details.setdefault("phase", phase)
        details.setdefault("execution_id", execution_id)
        if isinstance(error, AIError):
            failure = AIError(
                error.code,
                category=error.category,
                retryable=error.retryable,
                operation_id=error.operation_id,
                safe_details=details,
                diagnostics=error.diagnostics,
            )
        else:
            failure = AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details=details,
            )
        # The raised exception gains a traceback and cause that can retain the cancellation frame.
        self._background_failures[execution_id] = _copy_background_failure(failure)
        return failure

    def confirm_terminal_child(self, execution: ExecutionRecord) -> None:
        if execution.status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}:
            self._background_failures.pop(execution.execution_id, None)

    def _detach(
        self,
        task: "asyncio.Task[object]",
        label: str,
    ) -> None:
        if task.done():
            self._consume_done(task, label)
            return
        if task in self._detached_tasks:
            return
        self._detached_tasks.add(task)

        def consume(done: "asyncio.Task[object]") -> None:
            try:
                self._consume_done(done, label)
            finally:
                self._detached_tasks.discard(done)

        task.add_done_callback(consume)

    @staticmethod
    def _consume_done(
        task: "asyncio.Task[object]",
        label: str,
    ) -> None:
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except BaseException:  # noqa: BLE001
            _logger.exception("detached %s failed", label)


def _child_request_key(parent_execution_id: str, invocation_id: str) -> str:
    return canonical_sha256({
        "kind": "subagent", "parent_execution_id": parent_execution_id, "invocation_id": invocation_id,
    })



__all__ = ["SubagentDispatcher"]
