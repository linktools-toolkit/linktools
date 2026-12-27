#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution worker outcome reconciliation, under the existing producer authority."""

import asyncio
from typing import TYPE_CHECKING

from linktools.core import environ

from ..core import ExecutionStatus, JsonValue, StopReason, UsageMetrics
from ..errors import AIError, ErrorCode
from ..execution import ExecutionRecord
from ..persistence.runs import RuntimeAgentRunStore
from ._handoff import ExecutionHandoffScope
from ._terminal_handoff import _secondary_execution_error

if TYPE_CHECKING:
    from ..persistence.turns import SqlSessionTurns
    from ._local import LocalExecutionBackend
    from ._regenerable_turn import _AttachedGraphTurn

_logger = environ.get_logger("ai.runtime.local")


def _is_infrastructure_error(error: Exception) -> bool:
    if not isinstance(error, AIError):
        return False
    return error.code.value.startswith("STORAGE_") or error.code in {
        ErrorCode.AGENT_BINDING_UNAVAILABLE,
        ErrorCode.EXECUTION_HISTORY_UNAVAILABLE,
        ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
        ErrorCode.SERVICE_NOT_READY,
    }


async def settle_provider_error(
    backend: "LocalExecutionBackend", execution_id: str, error: Exception, *,
    agent_run_id: str | None, producer_generation: int | None,
) -> tuple[ExecutionRecord, bool]:
    """Settle or read back a provider failure; indicate existing terminal publication."""
    if isinstance(error, AIError) and error.code is ErrorCode.EXECUTION_CANCELLED:
        raise asyncio.CancelledError from error
    current = await backend.load_execution(
        execution_id,
        tenant_id=backend._tenant_id,
    )
    if current is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "execution_run", "reason": "execution_missing_after_provider_error"},
        )
    terminal = current.status in {
        ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
    }
    capability_writes = (backend._run_store.capability_writes
                         if isinstance(backend._run_store, RuntimeAgentRunStore) else None)
    rejected_capability_write = (
        agent_run_id is not None and capability_writes is not None
        and capability_writes.is_buffer_rejection(
            agent_run_id, execution_id=execution_id, error=error,
        )
    )
    rejected_execution_payload = (
        backend._execution_buffer is not None
        and backend._pending_turns.get(execution_id, tenant_id=backend._tenant_id) is None
        and await backend._execution_buffer.settle_rejection(execution_id, error)
    )
    if _is_infrastructure_error(error) and not (
        rejected_execution_payload or rejected_capability_write
        or isinstance(error, AIError) and error.code is ErrorCode.STORAGE_CONFLICT and terminal
    ):
        if (terminal or agent_run_id is None or producer_generation is None
                or not await backend._agent_run_lifecycle.settle_trace_buffer_failure(
                    agent_run_id, execution_id=execution_id,
                    producer_generation=producer_generation, error=error,
                )):
            raise
    if terminal and producer_generation is not None:
        await backend._discard_terminal_producer_tail(
            current, agent_run_id=agent_run_id, producer_generation=producer_generation,
        )
        await backend.publication.publish_persisted_terminal(current)
        return current, True
    if current.status not in {
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
    }:
        try:
            committed_failure = await backend.terminal_outcomes.commit_failure(
                current,
                error,
                agent_run_id=agent_run_id,
                producer_generation=producer_generation,
            )
            current = committed_failure
        except asyncio.CancelledError:
            raise
        except Exception as commit_error:
            try:
                persisted = await backend.load_execution(
                    execution_id,
                    tenant_id=backend._tenant_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as readback_error:  # noqa: BLE001
                raise _secondary_execution_error(
                    readback_error, error
                ) from error
            if persisted is not None and persisted.status in {
                ExecutionStatus.SUCCEEDED,
                ExecutionStatus.FAILED,
                ExecutionStatus.CANCELLED,
            }:
                _logger.exception(
                    "terminal finalization failed after durable execution terminal: execution=%s",
                    execution_id,
                )
            raise _secondary_execution_error(commit_error, error) from error
    if (isinstance(backend._run_store, RuntimeAgentRunStore)
            and current.status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED}):
        backend._run_store.release_step_event_receipt(agent_run_id)
    return current, False


async def settle_worker_cancel(
    backend: "LocalExecutionBackend", execution_id: str, error: asyncio.CancelledError, *,
    agent_run_id: str | None, producer_generation: int | None,
    graph_turn: "_AttachedGraphTurn | None", graph_turns: "SqlSessionTurns | None",
    handoff_scope: ExecutionHandoffScope, metric_error_code: str | None,
) -> tuple[str, str | None, bool] | None:
    """Return terminal metrics and whether the existing owner consumes cancellation."""
    if graph_turn is not None:
        observed = await backend.load_execution(execution_id, tenant_id=backend._tenant_id)
        if observed is not None and observed.status is ExecutionStatus.CANCELLING:
            assert graph_turns is not None
            if producer_generation is None:
                raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
            await backend._reconcile_cancelled_tool_claims(observed)
            effects, active_claims = await backend._reconcile_tool_effects(
                execution_id, tenant_id=backend._tenant_id,
            )
            if effects or active_claims:
                raise AIError(
                    ErrorCode.TOOL_EFFECT_UNKNOWN if effects else ErrorCode.STORAGE_RECOVERY_REQUIRED,
                    safe_details={
                        "phase": "graph_cancel",
                        "reason": "unconfirmed_tool_effects" if effects else "active_tool_claims",
                    },
                )
            settled = await backend.graph_execution.commit_error(
                observed, ExecutionStatus.CANCELLED, backend._captured_usage.get(execution_id, UsageMetrics()),
                turn=graph_turn, turns=graph_turns, producer_generation=producer_generation,
                error_code=ErrorCode.EXECUTION_CANCELLED.value, safe_error_details={},
                agent_run_id=agent_run_id,
            )
            return settled.status.value, settled.error_code, False
        return None
    # Cancellation can arrive outside the backend's request path. Once
    # settlement starts, a later control request must only drain it.
    if backend._tasks.get(execution_id) is asyncio.current_task():
        backend._worker_cancel_requests.add(execution_id)
    cleanup_details: dict[str, JsonValue] = {}
    if (
        isinstance(error.__cause__, AIError)
        and error.__cause__.code is ErrorCode.SANDBOX_CLEANUP_FAILED
    ):
        cleanup_details["secondary_error_code"] = (
            ErrorCode.SANDBOX_CLEANUP_FAILED.value
        )
    if (not cleanup_details and producer_generation is not None
            and (revoked := await backend._finish_revoked_worker(
                execution_id, agent_run_id=agent_run_id,
                producer_generation=producer_generation, admission=None,
            )) is not None):
        metric_status = (
            "SUPERSEDED" if producer_generation is None or revoked.producer_generation > producer_generation
            else revoked.status.value
        )
        metric_error_code = None if metric_status == "SUPERSEDED" else revoked.error_code
        return metric_status, metric_error_code, True
    current = await backend.load_execution(
        execution_id,
        tenant_id=backend._tenant_id,
    )
    if (
        producer_generation is None
        and current is not None
        and current.agent_run_seq > 0
    ):
        # An interrupted admission has not established this worker's
        # authority over whichever attempt won the durable claim.
        return None
    if current is not None and current.status is ExecutionStatus.FINALIZING:
        return "CANCELLED", metric_error_code, False
    if (handoff_scope.stopping and not cleanup_details
            and current is not None and current.status is ExecutionStatus.STARTED):
        effects, active_claims = await backend._reconcile_tool_effects(
            execution_id, tenant_id=backend._tenant_id,
        )
        if active_claims:
            raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED,
                safe_details={"phase": "runtime_handoff", "active_tool_claims": active_claims})
        if effects:
            current = await backend._commit_recovery_required(
                current, AIError(
                    ErrorCode.TOOL_EFFECT_UNKNOWN,
                    safe_details={"phase": "graph_cancel", "reason": "unconfirmed_tool_effects"},
                ), effects,
                producer_generation=producer_generation,
            )
        elif not current.restart_checkpoints:
            current = await backend.terminal_outcomes.commit_failure(
                current, AIError(ErrorCode.STORAGE_CONFLICT, safe_details={
                    "phase": "turn_owner_stopped", "restart_checkpoints": False,
                }), agent_run_id=agent_run_id, producer_generation=producer_generation,
            )
        if current.status is ExecutionStatus.STARTED:
            backend._agent_run_only_worker_exits.add(execution_id)
            backend._live_broker.handoff(execution_id)
        return current.status.value, current.error_code, True
    if current is not None and current.status is ExecutionStatus.CANCELLING:
        backend._worker_shutdown_requests.discard(execution_id)
        current = await backend.terminal_outcomes.commit_terminal(
            current,
            ExecutionStatus.CANCELLED,
            None,
            ErrorCode.EXECUTION_CANCELLED.value,
            StopReason.CANCELLED,
            agent_run_id=agent_run_id,
            producer_generation=producer_generation,
            safe_error_details=cleanup_details,
        )
    elif (
        current is not None
        and current.status
        not in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }
    ):
        current = await backend.terminal_outcomes.commit_terminal(
            current,
            ExecutionStatus.CANCELLED,
            None,
            ErrorCode.EXECUTION_CANCELLED.value,
            StopReason.CANCELLED,
            agent_run_id=agent_run_id,
            producer_generation=producer_generation,
            safe_error_details=cleanup_details,
        )
    if (
        current is not None
        and current.status is ExecutionStatus.RECOVERY_REQUIRED
    ):
        metric_status = current.status.value
        metric_error_code = current.error_code
    elif current is not None and current.status in {
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.FAILED,
        ExecutionStatus.CANCELLED,
    }:
        if producer_generation is not None and agent_run_id is not None:
            await backend._discard_terminal_producer_tail(
                current, agent_run_id=agent_run_id, producer_generation=producer_generation,
            )
        metric_status = current.status.value
        metric_error_code = current.error_code
    else:
        metric_status = "CANCELLED"
    return metric_status, metric_error_code, False
