#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression coverage for cancellation close failure propagation."""

from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
from types import SimpleNamespace

import pytest

from linktools.ai.errors import AIError, ErrorCode, ErrorDiagnostics
from linktools.ai.runtime._agent_run import _WorkerFailure
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.execution.events import LiveExecutionEventBroker
from linktools.ai.runtime._pending_turn import _PendingExecutionTurns


@pytest.mark.asyncio
async def test_local_execution_close_surfaces_recorded_worker_failure() -> None:
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend._tenant_id = "tenant"
    backend._execution_buffer = None
    backend._run_store = None
    backend._accepting = True
    backend._live_broker = LiveExecutionEventBroker()
    backend._pending_turns = _PendingExecutionTurns()
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=backend._pending_turns, buffer=None, broker=backend._live_broker,
        events=None, tenant_id="tenant",
    )
    backend.turn_lifecycle.monitors = {}
    backend.turn_lifecycle.owners = {}
    backend._tasks = {}
    backend._executor = SimpleNamespace(pending_background_tasks=())
    backend._subagent_dispatcher = None
    backend._checkpoint_tasks = set()
    backend._execution_durable_tasks = {}
    backend._recovery_reconcile_tasks = {}
    backend._worker_failures = {
        "execution": _WorkerFailure(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            {"phase": "local_execution_worker", "execution_id": "execution"},
        )
    }

    with pytest.raises(AIError) as error:
        await backend.close()

    assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert error.value.safe_details == {
        "phase": "local_execution_worker",
        "execution_id": "execution",
    }
    assert backend._worker_failures


def test_worker_failure_summarizes_existing_and_unexpected_errors() -> None:
    original = ValueError("payload must not be retained")
    full = ErrorDiagnostics.from_exception(original)
    error = AIError(
        ErrorCode.STORAGE_INTEGRITY_ERROR,
        safe_details={"phase": "storage"},
        diagnostics=full,
        operation_id="operation",
    )
    typed = _WorkerFailure.capture("execution", error, phase="turn_owner_lost")
    assert typed.code is error.code
    assert typed.category == error.category
    assert typed.retryable == error.retryable
    assert typed.operation_id == error.operation_id
    assert typed.safe_details == {"phase": "turn_owner_lost", "execution_id": "execution"}
    assert error.safe_details == {"phase": "storage"}
    assert typed.diagnostics is not None
    assert typed.diagnostics.cause_digest == full.cause_digest
    assert typed.diagnostics.exception_chain is None
    assert typed.diagnostics.traceback is None

    unexpected = _WorkerFailure.capture("execution", original, fallback_phase="recovery_reconcile")
    assert unexpected.code is ErrorCode.INTERNAL_ERROR
    assert unexpected.safe_details == {"phase": "recovery_reconcile", "execution_id": "execution"}
    diagnostic = unexpected.diagnostics
    assert diagnostic is not None
    assert diagnostic.content_omission_reason == "local_worker_failure_summary"
    assert diagnostic.exception_chain is None
    assert diagnostic.traceback is None
    assert "payload" not in diagnostic.exception_message
