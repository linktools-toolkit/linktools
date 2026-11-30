#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Focused durable recovery command regressions."""

from linktools.ai.persistence import Persistence
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest
from linktools.ai.agent import AgentBindingContract
from linktools.ai.agent._output import bind_output
from linktools.ai.core import (
    ExecutionEventType,
    ExecutionLineageKind,
    ExecutionStatus,
    OperationKind,
    OperationLedgerInput,
    OperationStatus,
    ResourceKind,
    ToolOperationStatus,
    canonical_sha256,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime._tool import ToolOperationRecord
from linktools.ai.persistence.contracts import ExecutionRecord, ToolOperationAdmission
from linktools.ai.persistence._recovery_commands import RuntimeRecoveryCommands
from linktools.ai.spec import AgentSpec
from linktools.ai.storage import StoredPayload

from ._runtime_test_helpers import execution_owner_fields

if TYPE_CHECKING:
    from pathlib import Path


def _binding() -> AgentBindingContract:
    output = bind_output()
    return AgentBindingContract(
        agent_spec=AgentSpec("agent", model="default", tool_retries=3, output_retries=3),
        model_contract={"route_id": "default", "model_identity": "test:model"},
        selected=(),
        subagents=(),
        output_mode=output.mode,
        output_schema=output.schema_definition,
    )


def _execution(now: datetime) -> ExecutionRecord:
    return ExecutionRecord(
        restart_checkpoints=True,
        durable_trace=True,
        execution_id="execution",
        session_id=None,
        parent_execution_id=None,
        root_execution_id="execution",
        previous_execution_id=None,
        fork_base_execution_id=None,
        lineage_kind=ExecutionLineageKind.RUN,
        status=ExecutionStatus.STARTED,
        revision=0,
        event_seq=0,
        agent_run_seq=1,
        error_code=None,
        safe_error_details={},
        created_at=now,
        updated_at=now,
        mode="run",
        planning=False,
        thinking=False,
        binding=_binding(),
        **execution_owner_fields(),
    )


def _tool(now: datetime, *, operation_id: str = "tool-operation") -> ToolOperationRecord:
    return ToolOperationRecord(
        tool_operation_id=operation_id,
        execution_id="execution",
        agent_run_id="agent-run",
        tool_call_id=f"call:{operation_id}",
        tool_name="tool",
        arguments_digest=canonical_sha256({"args": operation_id}),
        binding_digest="a" * 64,
        replay_safe=False,
        status=ToolOperationStatus.EFFECT_UNKNOWN,
        owner="worker",
        fence=3,
        error_code=ErrorCode.TOOL_EFFECT_UNKNOWN.value,
        created_at=now,
        updated_at=now,
    )


def _commands(state: Persistence) -> RuntimeRecoveryCommands:
    return RuntimeRecoveryCommands(
        state.execution.executions,
        state.execution.events,
        state.checkpoint.operations,
        state.checkpoint.tools,
        execution_operations=state.execution.operations,
        background_tasks=set(),
    )


def _resolution_operation(
    now: datetime,
    *,
    operation_id: str = "resolution-operation",
) -> OperationLedgerInput:
    return OperationLedgerInput(
        operation_id,
        "tenant",
        ResourceKind.TOOL_OPERATION,
        "tool-operation",
        "execution",
        OperationKind.TOOL_EFFECT_RESOLVE,
        OperationStatus.SUCCEEDED,
        canonical_sha256({"resolution": "not-applied"}),
        "tool-operation",
        canonical_sha256({"result": "pending"}),
        None,
        True,
        now,
        now,
    )


@pytest.mark.asyncio
async def test_recovery_status_and_resume_are_durable_nonterminal_events() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="execution-recovery", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    execution = _execution(now)
    try:
        await state.execution.executions.create_execution(execution)
        commands = _commands(state)
        recovery = await commands.commit_recovery_required(
            execution,
            error_code=ErrorCode.TOOL_EFFECT_UNKNOWN.value,
            safe_error_details={"operation_id": "tool-operation", "fence": 3},
        )
        assert recovery.status is ExecutionStatus.RECOVERY_REQUIRED
        assert recovery.result is None
        assert recovery.error_code == ErrorCode.TOOL_EFFECT_UNKNOWN.value
        assert recovery.error_diagnostics is None

        resumed = await commands.commit_resumed(recovery)
        assert resumed.status is ExecutionStatus.STARTED
        assert resumed.error_code is None
        assert resumed.safe_error_details == {}
        assert resumed.result is None

        events = await state.execution.events.list(
            execution.execution_id,
            tenant_id=state.execution.events.tenant_id,
            after_event_seq=0,
            limit=10,
        )
        assert tuple(value.event_type for value in events.items) == (
            ExecutionEventType.EXECUTION_RECOVERY_REQUIRED,
            ExecutionEventType.EXECUTION_RESUMED,
        )
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_recovery_cancel_intent_fences_stale_resume() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="recovery-cancel", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    execution = _execution(now)
    try:
        await state.execution.executions.create_execution(execution)
        commands = _commands(state)
        recovery = await commands.commit_recovery_required(
            execution,
            error_code=ErrorCode.TOOL_EFFECT_UNKNOWN.value,
            safe_error_details={"operation_id": "tool-operation", "fence": 3},
        )
        operation = OperationLedgerInput(
            "cancel-operation",
            "tenant",
            ResourceKind.EXECUTION,
            "execution",
            "execution",
            OperationKind.EXECUTION_CANCEL,
            OperationStatus.PENDING,
            canonical_sha256({"cancel": True}),
            None,
            None,
            None,
            True,
            now,
            now,
        )
        await commands.commit_cancel_intent(recovery, operation)
        fresh = await state.execution.executions.get(
            "execution",
            tenant_id="tenant",
        )
        assert fresh is not None
        assert fresh.status is ExecutionStatus.RECOVERY_REQUIRED
        assert fresh.revision == recovery.revision + 1
        assert fresh.event_seq == recovery.event_seq + 1

        with pytest.raises(AIError) as stale:
            await commands.commit_resumed(recovery)
        assert stale.value.code is ErrorCode.STORAGE_CONFLICT

        cancelling = await commands.commit_cancel_claim(fresh)
        assert cancelling.status is ExecutionStatus.CANCELLING
        assert cancelling.event_seq == fresh.event_seq

        events = await state.execution.events.list(
            "execution",
            tenant_id="tenant",
            after_event_seq=0,
            limit=10,
        )
        assert tuple(value.event_type for value in events.items) == (
            ExecutionEventType.EXECUTION_RECOVERY_REQUIRED,
            ExecutionEventType.CANCEL_REQUESTED,
        )
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_recovery_cancel_claim_reports_concurrent_intent_as_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="recovery-cancel-race", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    execution = _execution(now)
    try:
        await state.execution.executions.create_execution(execution)
        commands = _commands(state)
        recovery = await commands.commit_recovery_required(
            execution,
            error_code=ErrorCode.TOOL_EFFECT_UNKNOWN.value,
            safe_error_details={"operation_id": "tool-operation", "fence": 3},
        )
        concurrent = OperationLedgerInput(
            "concurrent-cancel",
            "tenant",
            ResourceKind.EXECUTION,
            "execution",
            "execution",
            OperationKind.EXECUTION_CANCEL,
            OperationStatus.PENDING,
            canonical_sha256({"cancel": "concurrent"}),
            None,
            None,
            None,
            True,
            now,
            now,
        )
        repository = state.execution.executions
        original_compare_and_swap = repository.compare_and_swap
        advanced = False

        async def race_compare_and_swap(*args, **kwargs):
            nonlocal advanced
            if not advanced:
                advanced = True
                await commands.commit_cancel_intent(recovery, concurrent)
                raise AIError(ErrorCode.STORAGE_CONFLICT, safe_details={})
            return await original_compare_and_swap(*args, **kwargs)

        monkeypatch.setattr(repository, "compare_and_swap", race_compare_and_swap)

        with pytest.raises(AIError) as raised:
            await commands.commit_cancel_claim(recovery)

        assert raised.value.code is ErrorCode.STORAGE_CONFLICT
        current = await state.execution.executions.get(
            "execution",
            tenant_id="tenant",
        )
        assert current is not None
        assert current.status is ExecutionStatus.RECOVERY_REQUIRED
        assert current.event_seq == recovery.event_seq + 1
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_not_applied_resolution_reopens_tool_with_next_fence() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="tool-resolution", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    try:
        await state.checkpoint.tools.reserve(_tool(now))
        operation = OperationLedgerInput(
            "resolution-operation",
            "tenant",
            ResourceKind.TOOL_OPERATION,
            "tool-operation",
            "execution",
            OperationKind.TOOL_EFFECT_RESOLVE,
            OperationStatus.SUCCEEDED,
            canonical_sha256({"resolution": "not-applied"}),
            "tool-operation",
            canonical_sha256({"result": "pending"}),
            None,
            True,
            now,
            now,
        )
        resolved = await _commands(state).resolve_tool_effect(
            operation,
            expected_fence=3,
            target_status=ToolOperationStatus.PENDING,
        )
        assert resolved.status is ToolOperationStatus.PENDING
        assert resolved.owner is None
        assert resolved.fence == 3

        claimed = await state.checkpoint.tools.admit(ToolOperationAdmission(
            execution_id=resolved.execution_id, tool_operation_id=resolved.tool_operation_id,
            agent_run_id=resolved.agent_run_id, recovery_agent_run_id=None,
            tool_call_id=resolved.tool_call_id,
            tool_name=resolved.tool_name, arguments_digest=resolved.arguments_digest,
            binding_digest=resolved.binding_digest, replay_safe=resolved.replay_safe, owner="next-worker",
        ))
        assert claimed.status is ToolOperationStatus.CLAIMED
        assert claimed.fence == 4
        assert claimed.owner == "next-worker"
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target_status", "result_payload", "error_code", "error_payload"),
    (
        (
            ToolOperationStatus.COMPLETED,
            StoredPayload.inline_json({"applied": True}),
            None,
            None,
        ),
        (
            ToolOperationStatus.FAILED,
            None,
            ErrorCode.TOOL_EXECUTION_FAILED.value,
            StoredPayload.inline_bytes(
                b'{"version":1,"kind":"tool_call_failed","message":"failed"}'
            ),
        ),
    ),
)
async def test_applied_and_failed_effect_resolutions_persist_tool_truth(
    target_status: ToolOperationStatus,
    result_payload: StoredPayload | None,
    error_code: str | None,
    error_payload: StoredPayload | None,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="tool-resolution-terminal", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    try:
        await state.checkpoint.tools.reserve(_tool(now))
        operation = _resolution_operation(now)
        resolved = await _commands(state).resolve_tool_effect(
            operation,
            expected_fence=3,
            target_status=target_status,
            result_payload=result_payload,
            error_code=error_code,
            error_payload=error_payload,
        )

        assert resolved.status is target_status
        assert resolved.result_payload == result_payload
        assert resolved.error_code == error_code
        assert resolved.error_payload == error_payload
        committed_operation = await state.checkpoint.operations.get(
            operation.operation_id,
            tenant_id="tenant",
        )
        assert committed_operation is not None
        assert committed_operation.status is OperationStatus.SUCCEEDED
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("conflict", "expected_error"),
    (
        ("fence", ErrorCode.TOOL_OPERATION_CONFLICT),
        ("idempotency", ErrorCode.IDEMPOTENCY_CONFLICT),
    ),
)
async def test_tool_effect_resolution_rejects_stale_fence_and_key_reuse(
    conflict: str,
    expected_error: ErrorCode,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="tool-resolution-conflict", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    try:
        await state.checkpoint.tools.reserve(_tool(now))
        commands = _commands(state)
        operation = _resolution_operation(now)
        if conflict == "idempotency":
            await commands.resolve_tool_effect(
                operation,
                expected_fence=3,
                target_status=ToolOperationStatus.PENDING,
            )
            operation = replace(
                operation,
                request_digest=canonical_sha256({"resolution": "different"}),
            )
            expected_fence = 3
        else:
            expected_fence = 2

        with pytest.raises(AIError) as raised:
            await commands.resolve_tool_effect(
                operation,
                expected_fence=expected_fence,
                target_status=ToolOperationStatus.PENDING,
            )
        assert raised.value.code is expected_error
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_active_restart_admits_a_new_execution_producer_and_fences_predecessor() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="restart-producer", tenant_id="tenant")
    execution = _execution(datetime.now(timezone.utc))
    try:
        repository = state.execution.executions
        await repository.create_execution(execution)
        resumed = await _commands(state).commit_resumed(execution)
        assert resumed.status is ExecutionStatus.STARTED
        assert resumed.revision == execution.revision + 1
        head = await repository.get(execution.execution_id, tenant_id="tenant")
        assert head.producer_generation == resumed.revision

        async def guard(transaction, generation):
            return await repository.require_execution_producer_in_transaction(
                transaction, execution.execution_id, expected_producer_generation=generation,
            )

        with pytest.raises(AIError) as stale:
            await repository.state_store.mutate(lambda transaction: guard(transaction, execution.revision))
        assert stale.value.code is ErrorCode.STORAGE_CONFLICT
        await repository.state_store.mutate(lambda transaction: guard(transaction, resumed.revision))
        with pytest.raises(AIError) as duplicate:
            await _commands(state).commit_resumed(execution)
        assert duplicate.value.code is ErrorCode.STORAGE_CONFLICT
        successor = await _commands(state).commit_resumed(resumed)
        assert successor.revision == resumed.revision + 1
        with pytest.raises(AIError) as superseded:
            await _commands(state).commit_resumed(execution)
        assert superseded.value.code is ErrorCode.STORAGE_CONFLICT
        with pytest.raises(AIError) as stale:
            await repository.state_store.mutate(lambda transaction: guard(transaction, resumed.revision))
        assert stale.value.code is ErrorCode.STORAGE_CONFLICT
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("unrelated_update", (False, True))
async def test_resume_recovers_its_own_lost_commit_acknowledgement(monkeypatch, unrelated_update) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="resume-ack", tenant_id="tenant")
    execution = _execution(datetime.now(timezone.utc))
    try:
        repository = state.execution.executions
        await repository.create_execution(execution)
        store_type = type(repository.state_store)
        original = store_type.mutate
        interrupted = False

        async def lose_ack(store, operation):
            nonlocal interrupted
            result = await original(store, operation)
            if store is repository.state_store and not interrupted:
                interrupted = True
                if unrelated_update:
                    await repository.compare_and_swap(
                        execution.execution_id,
                        tenant_id="tenant",
                        expected_revision=result.revision,
                        next_record=replace(result, revision=result.revision + 1),
                    )
                raise RuntimeError("commit acknowledgement lost")
            return result

        monkeypatch.setattr(store_type, "mutate", lose_ack)
        resumed = await _commands(state).commit_resumed(execution)
        assert interrupted
        assert resumed.revision == execution.revision + 1 + int(unrelated_update)
        head = await repository.get(execution.execution_id, tenant_id="tenant")
        assert head.producer_generation == execution.revision + 1
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_producer_guard_reuses_execution_without_history_control(
    tmp_path: "Path", monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = Persistence(PersistenceStorage.sqlite(tmp_path / "producer-guard.db"))
    await state.initialize(namespace="producer-guard", tenant_id="tenant")
    try:
        repository = state.execution.executions
        execution = await repository.create_execution(_execution(datetime.now(timezone.utc)))
        admitted = await repository.claim_next_agent_run(
            execution.execution_id, tenant_id="tenant", expected_revision=execution.revision,
            expected_agent_run_seq=execution.agent_run_seq, producer_claim_id="owner",
        )
        async def guard(transaction):
            original = transaction.get_record
            async def execution_only(key):
                assert key != repository._key("execution_history_head", ("execution",))
                return await original(key)
            with monkeypatch.context() as patch:
                patch.setattr(transaction, "get_record", execution_only)
                result = await repository.require_execution_producer_in_transaction(
                    transaction, "execution", expected_producer_generation=admitted.producer_generation,
                )
                assert await transaction.get_record(repository._key("execution", ("execution",))) == result[1]
                return result[0]
        from linktools.ai.execution import ExecutionControlRecord
        assert await repository.state_store.mutate(guard) == ExecutionControlRecord(
            execution_id=admitted.execution_id, status=admitted.status,
            producer_generation=admitted.producer_generation, producer_claim_id=admitted.producer_claim_id,
            history_seal_digest=admitted.history_seal_digest,
            budget_scope_id=admitted.budget_scope_id, retention_closed=admitted.retention_closed,
        )
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("failure,expected", (
    ("missing_execution", ErrorCode.STORAGE_INTEGRITY_ERROR),
    ("stale_generation", ErrorCode.STORAGE_CONFLICT),
    ("stale_generation_missing_execution", ErrorCode.STORAGE_INTEGRITY_ERROR),
    ("stale_revision", ErrorCode.STORAGE_CONFLICT),
    ("cancelled", ErrorCode.EXECUTION_CANCELLED),
    ("terminal", ErrorCode.STORAGE_CONFLICT),
    ("execution_guard", ErrorCode.STORAGE_CONFLICT),
))
async def test_producer_guard_batch_preserves_fail_closed_checks(
    tmp_path: "Path", monkeypatch: pytest.MonkeyPatch, backend: str, failure: str, expected: ErrorCode,
) -> None:
    from .test_incremental_projection_boundaries import _storage

    state = _storage(backend, tmp_path)
    state = Persistence(state)
    await state.initialize(namespace="producer-guard-failure", tenant_id="tenant")
    try:
        repository = state.execution.executions
        execution = _execution(datetime.now(timezone.utc))
        await repository.create_execution(execution)
        execution = await repository.claim_next_agent_run(
            execution.execution_id, tenant_id="tenant", expected_revision=execution.revision,
            expected_agent_run_seq=execution.agent_run_seq, producer_claim_id="owner",
        )
        if failure in ("cancelled", "terminal"):
            execution = await repository.compare_and_swap(
                execution.execution_id, tenant_id="tenant", expected_revision=execution.revision,
                next_record=replace(execution, revision=execution.revision + 1,
                    status=ExecutionStatus.CANCELLING if failure == "cancelled" else ExecutionStatus.SUCCEEDED),
            )
        execution_key = repository._key("execution", ("execution",))
        if failure in ("missing_execution", "stale_generation_missing_execution"):
            await repository.state_store.mutate(lambda transaction: transaction.delete_record(
                execution_key,
            ))
        async def guard(transaction):
            original = transaction.guard_record
            async def reject(key, **kwargs):
                if key == execution_key:
                    return None
                return await original(key, **kwargs)
            with monkeypatch.context() as patch:
                if failure == "execution_guard":
                    patch.setattr(transaction, "guard_record", reject)
                if failure == "stale_revision":
                    return await repository.compare_and_swap_in_transaction(
                        transaction, "execution", tenant_id="tenant", expected_revision=execution.revision - 1,
                        next_record=replace(execution, revision=execution.revision + 1),
                    )
                return await repository.require_execution_producer_in_transaction(
                    transaction, "execution", expected_producer_generation=execution.producer_generation + int(failure.startswith("stale_generation")),
                    allow_cancelling=False,
                )
        with pytest.raises(AIError) as raised:
            await repository.state_store.mutate(guard)
        assert raised.value.code is expected
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("command", ("cancel_intent", "tool_resolution"))
async def test_recovery_write_failure_rolls_back_its_operation_receipt(
    tmp_path: "Path", monkeypatch: pytest.MonkeyPatch, backend: str, command: str,
) -> None:
    from .test_incremental_projection_boundaries import _storage

    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="recovery-write-rollback", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    execution = replace(_execution(now), status=ExecutionStatus.RECOVERY_REQUIRED)
    tool = _tool(now)
    try:
        await state.execution.executions.create_execution(execution)
        await state.checkpoint.tools.reserve(tool)
        commands = _commands(state)
        if command == "cancel_intent":
            operation = replace(
                _resolution_operation(now),
                operation_id="cancel-operation",
                resource_kind=ResourceKind.EXECUTION,
                resource_id=execution.execution_id,
                operation_kind=OperationKind.EXECUTION_CANCEL,
                status=OperationStatus.PENDING,
                result_ref=None,
                result_digest=None,
            )
            repository = state.execution.executions
            ledger = state.execution.operations
        else:
            operation = _resolution_operation(now)
            repository = state.checkpoint.tools
            ledger = state.checkpoint.operations
        group = repository.state_store.storage_group
        original = type(group).mutate
        reached_write = False

        async def fail_write(current_group, stores, callback):
            async def mutate(transactions):
                transaction = transactions.transaction(repository.state_store)

                async def reject(*args, **kwargs):
                    nonlocal reached_write
                    reached_write = True
                    raise AIError(ErrorCode.STORAGE_UNAVAILABLE, safe_details={})

                with monkeypatch.context() as patch:
                    patch.setattr(
                        transaction,
                        "insert_facts" if command == "cancel_intent" else "replace_record",
                        reject,
                    )
                    return await callback(transactions)
            return await original(current_group, stores, mutate)

        with monkeypatch.context() as patch:
            patch.setattr(type(group), "mutate", fail_write)
            with pytest.raises(AIError) as failed:
                if command == "cancel_intent":
                    await commands.commit_cancel_intent(execution, operation)
                else:
                    await commands.resolve_tool_effect(
                        operation, expected_fence=3,
                        target_status=ToolOperationStatus.PENDING,
                    )
        assert reached_write
        assert failed.value.code is ErrorCode.STORAGE_UNAVAILABLE
        assert await ledger.get(operation.operation_id, tenant_id="tenant") is None
        assert await state.execution.executions.get("execution", tenant_id="tenant") == execution
        assert await state.checkpoint.tools.get_operation("tool-operation", tenant_id="tenant") == tool
        assert not (await state.execution.events.list(
            "execution", tenant_id="tenant", after_event_seq=0, limit=10,
        )).items
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("command", ("cancel_intent", "tool_resolution"))
async def test_recovery_repository_rejects_stale_state_before_receipt_admission(
    tmp_path: "Path", backend: str, command: str,
) -> None:
    from linktools.ai.core import OperationLedgerRecord
    from .test_incremental_projection_boundaries import _storage

    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="recovery-admission-fence", tenant_id="tenant")
    now = datetime.now(timezone.utc)
    execution = replace(_execution(now), status=ExecutionStatus.RECOVERY_REQUIRED)
    tool = _tool(now)
    admission_attempted = False

    async def admit_operation() -> OperationLedgerRecord:
        nonlocal admission_attempted
        admission_attempted = True
        raise AIError(ErrorCode.STORAGE_UNAVAILABLE, safe_details={})

    try:
        await state.execution.executions.create_execution(execution)
        await state.checkpoint.tools.reserve(tool)
        with pytest.raises(AIError) as conflict:
            if command == "cancel_intent":
                repository = state.execution.executions
                await repository.state_store.mutate(
                    lambda transaction: repository.record_recovery_cancel_in_transaction(
                        transaction, replace(execution, revision=execution.revision + 1),
                        operation_id="cancel-operation", admit_operation=admit_operation,
                    )
                )
            else:
                repository = state.checkpoint.tools
                await repository.state_store.mutate(
                    lambda transaction: repository.resolve_effect_in_transaction(
                        transaction, tool.tool_operation_id,
                        execution_id=tool.execution_id, expected_fence=tool.fence - 1,
                        target_status=ToolOperationStatus.PENDING,
                        result_payload=None, error_code=None, error_payload=None,
                        admit_operation=admit_operation,
                    )
                )
        assert conflict.value.code is (
            ErrorCode.STORAGE_CONFLICT if command == "cancel_intent"
            else ErrorCode.TOOL_OPERATION_CONFLICT
        )
        assert not admission_attempted
        assert await state.execution.executions.get("execution", tenant_id="tenant") == execution
        assert await state.checkpoint.tools.get_operation("tool-operation", tenant_id="tenant") == tool
    finally:
        await state.close()
