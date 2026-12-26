#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution state checkpoint commands."""

import asyncio
from collections.abc import Sequence
from dataclasses import replace

from ..errors import AIError, ErrorCode
from .contracts import (
    ExecutionEventAppend,
    ExecutionHistorySealRecord,
    ExecutionRepository,
    ExecutionRunSealHead,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
)
from .durability import (
    CommitObservation,
    DurableCommitState,
    run_durable_commit,
)
from ._step_contracts import AgentRunCheckpoint, AgentRunRecord, StepEvent
from ._step_projection_contracts import PreparedExecutionProjection, PreparedAgentRunCheckpointBatch
from ._step_archive import StateStepArchive
from .state import StateGroupTransaction, StateStore, StateTransaction
from ._execution_repositories import ExecutionRepositoryImpl


class ExecutionStateCommands:
    """Commit execution audit, step projection, and terminal state together."""

    def __init__(
        self,
        state_store: StateStore,
        executions: ExecutionRepository,
        steps: StateStepArchive | None,
        *,
        background_tasks: "set[asyncio.Task[object]]",
    ) -> None:
        self._state_store = state_store
        self._executions = executions
        self._steps = steps
        self._background_tasks = background_tasks

    async def commit_terminal_checkpoint(
        self,
        commit: ExecutionTerminalCommit,
        *,
        agent_run: AgentRunRecord | None,
        step_events: Sequence[StepEvent] = (),
        checkpoints: Sequence[AgentRunCheckpoint] = (),
        audit_events: Sequence[ExecutionEventAppend] = (),
    ) -> ExecutionTerminalCommitResult:
        if not commit.execution.durable_trace and (agent_run is not None or step_events or checkpoints):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "checkpoint_commit", "reason": "checkpoint_data_without_durable_trace"},
            )
        if isinstance(self._executions, ExecutionRepositoryImpl):
            await self._executions.prepare_content(replace(commit.execution, result=commit.result))
        prepared_checkpoints = ()
        if self._steps is not None and agent_run is not None:
            await self._steps.prepare_run_registration(agent_run)
        if self._steps is not None and agent_run is not None and checkpoints:
            prepared_checkpoints = await self._steps.prepare_checkpoints(
                agent_run,
                checkpoints,
            )
        history_seal = _execution_history_seal(
            commit,
            audit_events=audit_events,
            projections=(),
            current_run=agent_run,
            current_events=step_events,
            current_batch=(
                prepared_checkpoints
                if isinstance(prepared_checkpoints, PreparedAgentRunCheckpointBatch)
                else None
            ),
        ) if commit.execution.durable_trace else None

        async def mutate(
            transaction: StateTransaction,
            step_transaction: StateTransaction | None,
        ) -> ExecutionTerminalCommitResult:
            if commit.producer_generation is not None:
                execution_guard = await self._executions.require_execution_producer_in_transaction(
                    transaction, commit.execution.execution_id,
                    expected_producer_generation=commit.producer_generation,
                )
            else:
                execution_guard = await self._executions.require_execution_history_write_in_transaction(
                    transaction, commit.execution.execution_id,
                )
            effective_commit = replace(commit, execution=replace(
                commit.execution, history_seal_digest=None if history_seal is None else history_seal.seal_digest,
            ))
            if effective_commit.idempotency is None:
                idempotency = (
                    await self._executions.terminal_idempotency_in_transaction(
                        transaction,
                        effective_commit,
                    )
                )
                effective_commit = replace(effective_commit, idempotency=idempotency)
            if (
                self._steps is None
                and agent_run is not None
                and (step_events or checkpoints)
            ):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "checkpoint_commit", "reason": "checkpoint_data_without_step_store"},
                )
            if self._steps is not None and agent_run is not None:
                if step_transaction is None:
                    raise AIError(
                        ErrorCode.STORAGE_DEPENDENCY_NOT_READY,
                        safe_details={"phase": "execution_admission", "reason": "step_transaction_not_enlisted"},
                    )
                await self._steps.sync_projection_in_transaction(
                    step_transaction,
                    agent_run,
                    events=step_events,
                    checkpoints=(
                        prepared_checkpoints.checkpoints
                        if isinstance(prepared_checkpoints, PreparedAgentRunCheckpointBatch)
                        else ()
                    ),
                    execution_id=commit.execution.execution_id,
                    execution_guard=execution_guard,
                )
            if history_seal is not None:
                await self._executions.put_history_seal_in_transaction(transaction, history_seal)
            return await self._executions.commit_terminal_in_transaction(
                transaction,
                effective_commit,
                pending_events=audit_events,
            )

        async def readback() -> CommitObservation[ExecutionTerminalCommitResult]:
            try:
                execution = await self._executions.get(
                    commit.execution.execution_id,
                    tenant_id=self._executions.tenant_id,
                )
                seal = await self._executions.get_history_seal(
                    commit.execution.execution_id,
                    tenant_id=self._executions.tenant_id,
                ) if history_seal is not None else None
            except AIError as error:
                if error.code is ErrorCode.STORAGE_INTEGRITY_ERROR:
                    return CommitObservation(
                        DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                        error=error,
                    )
                return CommitObservation(
                    DurableCommitState.UNRESOLVED,
                    error=error,
                )
            if execution is None or history_seal is not None and seal is None:
                return CommitObservation(DurableCommitState.NOT_COMMITTED)
            expected_revision = commit.expected_revision + len(audit_events) + 1
            expected_event_seq = (
                commit.expected_event_seq + len(audit_events) + 1
            )
            if (
                execution.history_seal_digest == (None if history_seal is None else history_seal.seal_digest)
                and seal == history_seal
                and execution.status is commit.execution.status
                and execution.result == commit.result
                and execution.error_code == commit.execution.error_code
                and execution.revision == expected_revision
                and execution.event_seq == expected_event_seq
            ):
                return CommitObservation(
                    DurableCommitState.COMMITTED,
                    value=ExecutionTerminalCommitResult(
                        execution,
                        commit.result,
                    ),
                )
            if execution.result is not None:
                return CommitObservation(
                    DurableCommitState.PARTIAL_INTEGRITY_ERROR,
                    error=AIError(
                        ErrorCode.STORAGE_INTEGRITY_ERROR,
                        safe_details={"phase": "checkpoint_commit", "reason": "unfinished_execution_has_result"},
                    ),
                )
            return CommitObservation(DurableCommitState.NOT_COMMITTED)

        stores = [self._state_store]
        if self._steps is not None and agent_run is not None:
            stores.extend(self._steps.transaction_stores)

        async def commit_group(group: StateGroupTransaction) -> ExecutionTerminalCommitResult:
            return await mutate(
                group.transaction(self._state_store),
                group.transaction(self._steps.state_store)
                if self._steps is not None and agent_run is not None else None,
            )

        outcome = await run_durable_commit(
            lambda: self._state_store.storage_group.mutate(tuple(dict.fromkeys(stores)), commit_group),
            readback,
            background_tasks=self._background_tasks,
        )
        if outcome.state is DurableCommitState.COMMITTED:
            if outcome.value is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "checkpoint_commit", "reason": "terminal_checkpoint_commit_value_missing"},
                )
            if outcome.cancelled:
                raise asyncio.CancelledError
            return outcome.value
        if outcome.state is DurableCommitState.NOT_COMMITTED:
            if outcome.error is not None:
                raise outcome.error
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        if outcome.state is DurableCommitState.PARTIAL_INTEGRITY_ERROR:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                "terminal checkpoint left partial durable state",
            ) from outcome.error
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "execution_terminal_checkpoint_commit"}) from outcome.error


def _execution_history_seal(
    commit: ExecutionTerminalCommit,
    *,
    audit_events: Sequence[ExecutionEventAppend],
    projections: Sequence[PreparedExecutionProjection],
    current_run: AgentRunRecord | None,
    current_events: Sequence[StepEvent],
    current_batch: PreparedAgentRunCheckpointBatch | None,
) -> ExecutionHistorySealRecord:
    heads = [
        ExecutionRunSealHead(
            projection.run.agent_run_id,
            projection.target_event_offset,
            projection.target_checkpoint_offset,
            projection.target_transcript_message_count,
            projection.projection_digest,
            projection.target_interaction_offset,
        )
        for projection in projections
    ]
    if not projections and current_run is not None:
        heads.append(
            ExecutionRunSealHead(
                current_run.agent_run_id,
                len(current_events),
                0 if current_batch is None else len(current_batch.checkpoints),
                0
                if current_batch is None
                else current_batch.target_transcript_message_count,
                "empty"
                if current_batch is None or not current_batch.checkpoints
                else current_batch.checkpoints[-1].projection.digest,
                0,
            )
        )
    ordered_heads = tuple(sorted(heads, key=lambda head: head.agent_run_id))
    execution_event_high_water = (
        commit.expected_event_seq + len(audit_events) + 1
    )
    return ExecutionHistorySealRecord(
        execution_id=commit.execution.execution_id,
        run_heads=ordered_heads,
        execution_event_high_water=execution_event_high_water,
    )


__all__ = ["ExecutionStateCommands"]
