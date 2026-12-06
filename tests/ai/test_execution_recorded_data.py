#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recorded Agent data shares the authoritative execution transaction."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from linktools.ai.agent import AgentBindingContract
from linktools.ai.core import ExecutionEventType, ExecutionStatus, JsonValue, StopReason, UsageMetrics
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.contracts import ExecutionCancelRequestCommit, ExecutionRecord, ExecutionTerminalCommit, ResultRecord
from linktools.ai.persistence.state import Observed, StateTransaction
from linktools.ai.spec import AgentRecordRef

from .test_history_projection_conformance import _record


def _configured() -> ExecutionRecord:
    execution = _record(ExecutionStatus.STARTED, 1)
    contract = execution.binding
    assert isinstance(contract, AgentBindingContract)
    spec = replace(contract.agent_spec, record={"refs": AgentRecordRef("refs"), "count": AgentRecordRef("count")})
    return replace(
        execution, revision=1, producer_generation=1, producer_claim_id="claim",
        durable_trace=False, binding=replace(contract, agent_spec=spec),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
async def test_record_data_is_committed_together_and_fenced_after_cancel(tmp_path: Path, backend: str) -> None:
    storage = (PersistenceStorage.in_memory() if backend == "memory"
               else PersistenceStorage.sqlite(tmp_path / "recording.db"))
    state = Persistence(storage)
    await state.initialize(namespace="recording", tenant_id="tenant")
    repository = state.execution.executions
    current = _configured()

    def next_data(data: Mapping[str, JsonValue] | None) -> Mapping[str, JsonValue]:
        if data is None:
            return {"refs": ["one"], "count": 1}
        refs, count = data["refs"], data["count"]
        assert isinstance(refs, list) and isinstance(count, int)
        return {"refs": [*refs, "two"], "count": count + 1}

    async def update(transaction: StateTransaction) -> Observed[ExecutionRecord] | None:
        return await repository.update_recorded_data_in_transaction(
            transaction, "execution", tenant_id="tenant", producer_generation=1, update=next_data,
        )

    async def rollback(transaction: StateTransaction) -> None:
        assert await update(transaction) is not None
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, "rollback after recording")

    def unexpected_update(data: Mapping[str, JsonValue] | None) -> Mapping[str, JsonValue]:
        raise AssertionError("closed producer fence must not invoke update")

    try:
        await repository.create_execution(current)
        first = await repository.state_store.mutate(update)
        assert first is not None and first.value.recorded_data == {"refs": ["one"], "count": 1}
        with pytest.raises(AIError, match="rollback after recording"):
            await repository.state_store.mutate(rollback)
        observed = await repository.get_observed("execution", tenant_id="tenant")
        assert observed == first
        second = await repository.state_store.mutate(update)
        assert second is not None and second.value.recorded_data == {"refs": ["one", "two"], "count": 2}
        assert second.value.revision == first.value.revision + 1
        assert second.storage_revision == first.storage_revision + 1
        assert await repository.state_store.mutate(lambda transaction: repository.update_recorded_data_in_transaction(
            transaction, "execution", tenant_id="tenant", producer_generation=2, update=unexpected_update,
        )) is None
        await repository.request_cancel(ExecutionCancelRequestCommit(
            "execution", second.value.revision, second.value.event_seq, "cancel", second.value.updated_at,
        ))
        assert await repository.state_store.mutate(lambda transaction: repository.update_recorded_data_in_transaction(
            transaction, "execution", tenant_id="tenant", producer_generation=1, update=unexpected_update,
        )) is None
        cancelled = await repository.get("execution", tenant_id="tenant")
        assert cancelled is not None and cancelled.status is ExecutionStatus.CANCELLING
        assert cancelled.recorded_data == second.value.recorded_data
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
async def test_terminal_publication_keeps_authoritatively_recorded_data(tmp_path: Path, backend: str) -> None:
    path = tmp_path / "recording.db"
    storage = (PersistenceStorage.in_memory() if backend == "memory" else PersistenceStorage.sqlite(path))
    async with Persistence.open("terminal-recording", storage=storage, tenant_id="tenant") as state:
        repository = state.execution.executions
        initial = _configured()
        await repository.create_execution(initial)
        recorded = await repository.state_store.mutate(lambda transaction: repository.update_recorded_data_in_transaction(
            transaction, "execution", tenant_id="tenant",
            producer_generation=1, update=lambda _: {"refs": ["one"], "count": 1},
        ))
        assert recorded is not None
        # Settlement owns the recorded data, not the proposed terminal payload.
        terminal = replace(
            recorded.value, recorded_data=None, status=ExecutionStatus.FAILED, error_code="EXECUTION_FAILED",
        )
        receipt = await repository.commit_terminal(ExecutionTerminalCommit(
            recorded.value.revision, recorded.value.event_seq, terminal,
            ResultRecord(None, StopReason.ERROR, UsageMetrics(), terminal.updated_at),
            ExecutionEventType.EXECUTION_FAILED, {"error_code": "EXECUTION_FAILED", "safe_error_details": {}},
            producer_generation=1,
        ))
        assert receipt.execution.recorded_data == {"refs": ["one"], "count": 1}
        assert await repository.state_store.mutate(lambda transaction: repository.update_recorded_data_in_transaction(
            transaction, "execution", tenant_id="tenant", producer_generation=1,
            update=lambda _: {"refs": [], "count": 0},
        )) is None
        loaded = await repository.get("execution", tenant_id="tenant")
        assert loaded == receipt.execution
        assert loaded is not None
        with pytest.raises(AIError) as rejected:
            await repository.compare_and_swap(
                "execution", tenant_id="tenant", expected_revision=loaded.revision,
                next_record=replace(loaded, recorded_data=None, revision=loaded.revision + 1),
            )
        assert rejected.value.code is ErrorCode.EXECUTION_RESULT_CONFLICT
    if backend == "sqlite":
        async with Persistence.open("terminal-recording", storage=PersistenceStorage.sqlite(path), tenant_id="tenant") as reopened:
            loaded = await reopened.execution.executions.get("execution", tenant_id="tenant")
            assert loaded is not None and loaded.recorded_data == {"refs": ["one"], "count": 1}
