#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare the storage-backed capabilities and split recovery for canonical turns."""

import secrets
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from ..agent import AgentBindingContract
from ..errors import AIError, ErrorCode
from ..persistence import PersistenceDomain
from ..persistence.repositories import BudgetRepositoryImpl
from ._feature_policy import _runtime_feature_policy

if TYPE_CHECKING:
    from pydantic_ai_harness.step_persistence import StepPersistence
    from ..agent import AgentBinding
    from ..core import JsonValue
    from ..persistence import Persistence
    from ..persistence.state import StateStore, StateStorageGroup
    from ..persistence.turns import SessionTurnKey
    from ..capability.planning import PlanningStore
    from ..capability.steps import AtomicStepPersistence
    from ..persistence.contracts import ToolOperationRecord
    from ._agent_binding_resolver import _AgentBindingResolver
    from ._budget import RunBudgetContext
    from ._canonical_split_step import _CanonicalSplitStep, _PreparedSplitWaitingRecovery
    from ._local import LocalExecutionBackend
    from ._tool import RuntimeToolOperationBridge


class _CanonicalTurnStorage:
    def __init__(
        self, state: "Persistence", backend: "LocalExecutionBackend", *,
        prepare_session_step: Callable[[], Awaitable["StepPersistence"]],
        enable_turn_sessions: bool,
        turn_state: "StateStore",
        conversation_group: "StateStorageGroup",
        namespace: str,
        tenant_id: str,
    ) -> None:
        self._state = state
        self._backend = backend
        self._prepare_session_step = prepare_session_step
        self._turn_state = turn_state
        self._conversation_group = conversation_group
        self._namespace = namespace
        self._tenant_id = tenant_id
        self.split_source = state._configured_split_step_source() if enable_turn_sessions else None
        self._budget_repository = state.execution.budgets

    @property
    def budget_preparer(self) -> "Callable[[SessionTurnKey, int], RunBudgetContext] | None":
        repository = self._budget_repository
        return (self.prepare_canonical_budget
                if type(repository) is BudgetRepositoryImpl
                and repository.state_store.storage_group is self._turn_state.storage_group else None)

    async def read_split_effects(self, turn_id: str) -> "tuple[ToolOperationRecord, ...]":
        return await self._state.checkpoint.tools.list_by_execution(turn_id, tenant_id=self._tenant_id)

    async def open_split_recovery_source(self) -> "_CanonicalSplitStep":
        from ._canonical_split_step import _CanonicalSplitStep

        source, native, _, _ = await self._state._open_split_step_archive()
        return _CanonicalSplitStep(
            self._state.session_turns, source, native, read_effects=self.read_split_effects,
            stop_effects=(self._state.checkpoint.tools, self._tenant_id),
        )

    async def prepare_split_wait_resume(
        self, source: "_CanonicalSplitStep", key: "SessionTurnKey", generation: int,
        binding_payload: "JsonValue", resolver: "_AgentBindingResolver", *, ready: bool,
    ) -> "_PreparedSplitWaitingRecovery":
        from ._tool import RuntimeToolOperationBridge

        if binding_payload is None:
            raise AIError(
                ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "tool_receipt_readback", "reason": "execution_binding_missing"},
            )
        # This unbound bridge only decodes the persisted native leaf. It
        # has no canonical write boundary or ability to dispatch.
        receipt_reader = RuntimeToolOperationBridge(
            self._state.checkpoint.tools, self._state.object_store(PersistenceDomain.CHECKPOINT),
            namespace=self._namespace, tenant_id=self._tenant_id, execution_id=key.turn_id, agent_run_id=key.turn_id,
            binding_digest=AgentBindingContract.from_payload(binding_payload).binding_digest,
            owner=secrets.token_hex(16), background_tasks=set(), fresh_execution=False,
        )
        return await source.prepare_waiting_recovery(
            key, generation=generation, checkpoint=self._state.checkpoint, tenant_id=self._tenant_id,
            binding_payload=binding_payload, resolver=resolver, read_payload=self._backend.read_deferred_payload,
            tools=receipt_reader, ready=ready,
        )

    async def prepare_canonical_step(
        self, binding: "AgentBinding", key: "SessionTurnKey", generation: int, *, settled_split: bool = False,
    ) -> "tuple[AtomicStepPersistence, RuntimeToolOperationBridge] | None":
        from ..capability.steps import AtomicStepPersistence
        from ..persistence import SqlStepStore
        from ._step_store import RuntimeStepStore
        from ._tool import RuntimeToolOperationBridge

        policy = _runtime_feature_policy(binding.compiled_agent.runtime_contributions)
        if not policy.session.checkpoints:
            return None
        coowned = all(member.storage_group is self._conversation_group for member in (
            self._state.execution.executions.state_store, self._state.checkpoint.tools.state_store,
        ))
        if not coowned and self.split_source is None:
            raise AIError(
                ErrorCode.STORAGE_CAPABILITY_MISSING,
                "Session checkpoints require coowned SQL storage or a supported split SQL topology",
            )
        native = await self._prepare_session_step()
        if (type(native) is not AtomicStepPersistence or type(native.store) is not SqlStepStore
                or native.store.store_key != SqlStepStore.scope_key(namespace=self._namespace, tenant_id=self._tenant_id)):
            raise AIError(ErrorCode.STORAGE_DEPENDENCY_NOT_READY, "Canonical Step requires native SQL persistence")
        turn_store = self._state.session_turns
        selected_store = self._turn_state
        split_source = None
        split_approval_ref = None
        if native.store.storage_context.engine is not selected_store.storage_group.context.engine:
            if self.split_source is None:
                raise AIError(ErrorCode.STORAGE_CAPABILITY_MISSING,
                              "Cross-store Step requires provisioned separate Conversation and Execution/Checkpoint databases")

            from ._canonical_split_step import _CanonicalSplitStep

            split_approval_ref = _CanonicalSplitStep.approval_tool(
                binding, policy, capture_frontier=native.capture_frontier,
                generation=generation, settled=settled_split,
            )
            selected_store = self.split_source
            if (native.store.storage_context is not selected_store.context
                    or not native.store.backup_supported):
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            split_source = _CanonicalSplitStep(
                turn_store, selected_store, native.store, read_effects=self.read_split_effects,
            )
        tools = RuntimeToolOperationBridge(
            self._state.checkpoint.tools, self._state.object_store(PersistenceDomain.CHECKPOINT),
            namespace=self._namespace, tenant_id=self._tenant_id, execution_id=key.turn_id, agent_run_id=key.turn_id,
            binding_digest=binding.binding_digest, owner=secrets.token_hex(16),
            background_tasks=set(), fresh_execution=generation == 1,
            split_approval_ref=split_approval_ref,
        )
        store = RuntimeStepStore.for_canonical_turn(
            native.store, tools, turn_store=turn_store, state_store=selected_store,
            key=key, generation=generation, run_id=key.turn_id, split_source=split_source,
        )
        return replace(native, store=store, run_id=key.turn_id), tools

    def prepare_canonical_plan(self, key: "SessionTurnKey", generation: int) -> "PlanningStore":
        from ..capability.planning import PlanningStore
        from ..persistence.planning import PlanStateStore

        async def guard(transaction):
            await self._state.session_turns.guard_step_in_transaction(transaction, key, generation=generation)

        return PlanningStore(PlanStateStore(
            self._turn_state,
            namespace=self._namespace, tenant_id=self._tenant_id,
            owner_kind="session", owner_id=key.session_id, _before_edit=guard,
        ))

    def prepare_canonical_budget(self, key: "SessionTurnKey", generation: int) -> "RunBudgetContext":
        from ._budget import RunBudgetContext
        scope = "turn:" + key.turn_id

        async def guard(transaction):
            await self._state.session_turns.guard_step_in_transaction(transaction, key, generation=generation)

        authority = self._turn_state, guard
        return RunBudgetContext(
            self._budget_repository, scope, key.turn_id, key.turn_id, _turn_generation=generation,
            _guarded_admit_model=lambda request_id: self._budget_repository.admit_model(
                scope, request_id, turn_authority=authority,
            ),
            _guarded_admit_tool=lambda call_id: self._budget_repository.admit_tool(
                scope, call_id, turn_authority=authority,
            ),
        )
