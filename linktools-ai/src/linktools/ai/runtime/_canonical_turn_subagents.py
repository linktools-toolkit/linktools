#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bind native child execution to the canonical turn lifecycle."""

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from ..errors import AIError, ErrorCode
from ..persistence.repositories import ExecutionRepositoryImpl, ToolRepositoryImpl
from ._subagent import _delegation_tool_names

if TYPE_CHECKING:
    from ..agent import AgentBinding
    from ..core import ExecutionMode, JsonValue, Principal
    from ..persistence import Persistence
    from ..persistence.contracts import ToolOperationRecord
    from ..persistence.state import StateStore
    from ..persistence.turns import SessionTurnKey
    from ..spec import RepositoryInstructions
    from ._agent_executor import _NativeSubagentLeaf
    from ._execution import DefaultExecutionService
    from ._local import LocalExecutionBackend
    from ._regenerable_turn import _AdmittedTurn
    from ._subagent import SubagentDispatcher
    from ._tool import RuntimeToolOperationBridge


class _CanonicalTurnSubagents:
    def __init__(
        self, state: "Persistence", backend: "LocalExecutionBackend", dispatcher: "SubagentDispatcher",
        execution: "DefaultExecutionService", *, turn_state: "StateStore",
    ) -> None:
        self._state = state
        self._backend = backend
        self._dispatcher = dispatcher
        self._execution = execution
        self._turn_state = turn_state
        self.available = (
            type(state.checkpoint.tools) is ToolRepositoryImpl
            and type(state.execution.executions) is ExecutionRepositoryImpl
            and state.checkpoint.tools.state_store.storage_group is turn_state.storage_group
            and state.execution.executions.state_store.storage_group is turn_state.storage_group
        )

    async def cancel_native_subagents(
        self, key: "SessionTurnKey", admitted: "Principal", actor: "Principal",
    ) -> frozenset[str]:
        repository = self._state.execution.executions
        if type(repository) is not ExecutionRepositoryImpl:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "native_subagent_cancel", "reason": "canonical_execution_repository_required"},
            )
        return await self._dispatcher.cancel_native_children(repository, key, admitted, actor)

    @asynccontextmanager
    async def prepare_native_subagents(
        self, turn: "_AdmittedTurn", binding: "AgentBinding", principal: "Principal",
        instructions: Callable[[], "RepositoryInstructions | None"],
    ) -> AsyncIterator["_NativeSubagentLeaf"]:
        turns = self._state.session_turns
        tools = self._state.checkpoint.tools
        executions = self._state.execution.executions
        if (turns is None or turn.native_step is None or turn.split_source is not None
                or type(tools) is not ToolRepositoryImpl or turn.native_step[1]._repository is not tools
                or type(executions) is not ExecutionRepositoryImpl
                or tools.state_store.storage_group is not self._turn_state.storage_group
                or executions.state_store.storage_group is not self._turn_state.storage_group):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        async def stop_children() -> frozenset[str] | None:
            row = await turns.get_turn(turn.key)
            if row is None or row["generation"] != turn.generation or row["state"] != "cancelling":
                return None
            # Handoff also cancels the coroutine, but only a committed
            # Stop authorizes durable child cancellation.
            children = await self._dispatcher.cancel_native_children(executions, turn.key, principal, principal)
            # The child drain verifies native lineage and durable terminal
            # status. Match it to the original claimed parent receipt.
            turn.native_stopped_delegates.update(
                (proof.decision.operation_id, proof.decision.owner, proof.decision.fence, proof.invocation_id)
                for proof in parent.child_approvals.values()
                if proof.invocation_id in children
            )
            return children

        async with self._backend.turn_lifecycle.canonical_subagent_parent(
            turn.key, turn.generation, principal, stop_children=stop_children,
        ) as parent:
            yield lambda capability: self._dispatcher.claimed_native_leaf(
                turns=turns, key=turn.key, generation=turn.generation, tools=tools, principal=principal,
                binding=binding, capability=capability, mode=turn.mode,
                instructions=instructions,
            )

    async def recover_native_subagent(
        self, key: "SessionTurnKey", generation: int, principal: "Principal", binding: "AgentBinding",
        mode: "ExecutionMode", tools: "RuntimeToolOperationBridge", original: "ToolOperationRecord",
        args: Mapping[str, "JsonValue"], start_reserved: bool,
    ) -> "ToolOperationRecord":
        if original.tool_name not in _delegation_tool_names(binding.binding_contract):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        reserved = None
        if start_reserved:
            from ._native_subagent import NativeSubagentAdmission
            from ._tool import ToolOperationDecision

            if original.owner is None:
                raise AIError(
                    ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={"recovery_stage": "subagent", "reason": "native_child_original_claim_unowned"},
                )
            reserved = NativeSubagentAdmission(
                self._state.session_turns, key, generation, self._state.checkpoint.tools,
                ToolOperationDecision(original.tool_operation_id, original.owner, original.fence, False),
                original.tool_call_id, principal, tool_name=original.tool_name, original=original,
            )
        child, result = await self._dispatcher.recover_native_result(
            key=key, original=original, args=args, principal=principal,
            binding=binding.binding_contract, mode=mode, timeout_seconds=0.0, reserved=reserved,
        )
        result_payload, error_code, error_payload = await tools.native_delegate_payload(original, child, result)
        try:
            receipt = await self._backend._runtime_commands.start_commands.settle_native_subagent_result(
                self._state.session_turns, key, generation=generation, principal=principal, original=original,
                child=child, result_payload=result_payload, error_code=error_code, error_payload=error_payload,
                tool_name=original.tool_name,
            )
        except AIError as error:
            if error.code is not ErrorCode.STORAGE_COMMIT_UNKNOWN:
                raise
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"recovery_stage": "subagent", "reason": "native_child_result_commit_unconfirmed"},
            ) from error
        await self._execution.request_terminal_handoff(
            child.execution_id, tenant_id=principal.tenant_id, terminal_commit=child.conversation,
        )
        return receipt
