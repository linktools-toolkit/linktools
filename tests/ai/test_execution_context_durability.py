#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable Execution correlation and recovery-owner regressions."""

from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from linktools.ai.agent import AgentBindingContract
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.core import ExecutionLineageKind, ExecutionStatus, Principal
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.execution import ExecutionRequest
from linktools.ai.persistence.codec import decode_domain, encode_domain
from linktools.ai.persistence.contracts import ExecutionRecord, StoredUserInput
from linktools.ai.spec import CapabilityRef, AgentSpec
from linktools.ai.storage import StoredPayload


def _binding() -> AgentBindingContract:
    return AgentBindingContract(
        agent_spec=AgentSpec("agent", model="default", tool_retries=3, output_retries=3),
        model_contract={"provider": "test", "model": "fixture"},
        selected=(),
        subagents=(),
        output_mode="text",
        output_schema={"type": "string"},
    )


def _execution(*, correlation: dict[str, str | int]) -> ExecutionRecord:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    binding = _binding()
    return ExecutionRecord(
        execution_id="execution",
        session_id=None,
        parent_execution_id=None,
        root_execution_id="execution",
        previous_execution_id=None,
        fork_base_execution_id=None,
        lineage_kind=ExecutionLineageKind.RUN,
        status=ExecutionStatus.PENDING_START,
        revision=0,
        event_seq=0,
        agent_run_seq=0,
        error_code=None,
        safe_error_details={},
        created_at=now,
        updated_at=now,
        mode="run",
        planning=False,
        thinking=False,
        binding=binding,
        principal_id="user",
        principal_kind="user",
        stored_user_input=StoredUserInput(
            "text",
            StoredPayload.inline_text("hello"),
        ),
        correlation=correlation,
    )


def _backend(execution: ExecutionRecord) -> LocalExecutionBackend:
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend.publication = _RuntimeExecutionPublication(backend)
    backend._accepting = True
    backend._tenant_id = "tenant"
    backend._execution_trace_atomic = True
    backend._restore_binding = None
    backend._catalog = SimpleNamespace(
        binding=lambda digest: SimpleNamespace(
            binding_contract=execution.binding,
            binding_digest=digest,
        )
    )
    return backend


@pytest.mark.asyncio
async def test_local_binding_lookup_uses_binding_digest() -> None:
    durable = _binding()
    equivalent = replace(
        durable,
        agent_spec=replace(
            durable.agent_spec,
            description="non-semantic display label",
        ),
    )
    assert durable != equivalent
    assert durable.binding_digest == equivalent.binding_digest

    execution = _execution(correlation={})
    backend = _backend(execution)
    backend._catalog = SimpleNamespace(
        binding=lambda digest: SimpleNamespace(
            binding_contract=equivalent,
            binding_digest=digest,
        )
    )

    binding = await backend._execution_binding(execution)

    assert binding.binding_digest == execution.binding_digest
    assert binding.binding_contract == equivalent


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ("diagnostics", "route", "agent_revision", "capabilities", "output"))
async def test_local_binding_snapshot_keeps_semantic_identity_guards(change) -> None:
    execution = _execution(correlation={})
    original = execution.binding
    if change == "diagnostics":
        current = replace(original, model_contract={"api": "anthropic", "model": "fresh"})
    elif change == "route":
        current = replace(original, agent_spec=replace(original.agent_spec, model="other-route"))
    elif change == "agent_revision":
        current = replace(original, agent_spec=replace(original.agent_spec, revision=original.agent_spec.revision + 1))
    elif change == "capabilities":
        current = replace(original, selected=(CapabilityRef("capability", "different", 1),))
    else:
        current = replace(original, output_mode="structured", output_schema={"type": "object"})
    snapshot = SimpleNamespace(binding_contract=current, binding_digest=current.binding_digest)
    backend = _backend(execution)
    if change == "diagnostics":
        assert await backend._execution_binding(execution, snapshot) is snapshot
    else:
        with pytest.raises(AIError) as error:
            await backend._execution_binding(execution, snapshot)
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_local_start_accepts_matching_durable_correlation() -> None:
    execution = _execution(correlation={"trace_id": "durable", "attempt": 1})
    backend = _backend(execution)
    request = ExecutionRequest(
        user_prompt="hello",
        principal=Principal("user", "tenant"),
        idempotency_key="execution-correlation-start-0001",
        memory_scope=None,
        mode="run",
        planning=False,
        thinking=False,
        correlation={"trace_id": "durable", "attempt": 1},
    )

    await backend._validate_start(request, execution)


@pytest.mark.asyncio
async def test_local_start_ignores_correlation_drift_from_durable_execution() -> None:
    execution = _execution(correlation={"trace_id": "durable", "attempt": 1})
    backend = _backend(execution)
    request = ExecutionRequest(
        user_prompt="hello",
        principal=Principal("user", "tenant"),
        idempotency_key="execution-correlation-start-0001",
        memory_scope=None,
        mode="run",
        planning=False,
        thinking=False,
        correlation={"trace_id": "request", "attempt": 2},
    )

    await backend._validate_start(request, execution)

    assert dict(execution.correlation) == {"attempt": 1, "trace_id": "durable"}


def test_execution_record_correlation_wire_round_trips_current_shape() -> None:
    empty = _execution(correlation={})
    payload = encode_domain(empty)
    assert isinstance(payload, dict)
    assert payload["$dataclass"] == "execution_record"
    fields = payload["fields"]
    assert isinstance(fields, dict)
    assert "correlation" in fields

    decoded = decode_domain(payload, ExecutionRecord)
    assert decoded == empty
    assert dict(decoded.correlation) == {}

    populated = _execution(correlation={"trace_id": "trace", "attempt": 2})
    populated_payload = encode_domain(populated)
    assert isinstance(populated_payload, dict)
    populated_fields = populated_payload["fields"]
    assert isinstance(populated_fields, dict)
    assert "correlation" in populated_fields
    assert decode_domain(populated_payload, ExecutionRecord) == populated


def test_execution_correlation_is_normalized_and_immutable() -> None:
    execution = _execution(correlation={"trace_id": "trace", "attempt": 3})
    assert dict(execution.correlation) == {"attempt": 3, "trace_id": "trace"}

    changed = replace(execution, correlation={"trace_id": "other"})
    assert dict(execution.correlation) == {"attempt": 3, "trace_id": "trace"}
    assert dict(changed.correlation) == {"trace_id": "other"}
