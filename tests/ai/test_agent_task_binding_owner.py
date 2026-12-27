#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent-node binding keeps producer dispatch and captured contracts together."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from linktools.ai.agent import AgentBindingContract, bind_output
from linktools.ai.core import Principal
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.runtime.agent_execution import AgentExecutionPort
from linktools.ai.spec import AgentSpec
from linktools.ai.task import Task, TaskNode, TaskNodeInvocation
from linktools.ai.task.engine._agent import AgentTaskRunner


@pytest.mark.asyncio
async def test_agent_task_binding_preserves_snapshot_and_distinct_port_surfaces(monkeypatch) -> None:
    binding = AgentBindingContract(
        agent_spec=AgentSpec("agent", model="model", tool_retries=3, output_retries=3),
        model_contract={"route_id": "model", "model_identity": "test:model"},
        selected=(), subagents=(), output_mode="text", output_schema=bind_output().schema_definition,
    )
    reads = []
    starts = []
    gets = []
    principal = Principal("caller", "tenant", "service")
    execution = SimpleNamespace(execution_id="execution")

    class Port(AgentExecutionPort):
        @property
        def binding_contract(self) -> AgentBindingContract:
            reads.append("binding")
            return binding

        async def start(self, prompt: object, **kwargs: object) -> SimpleNamespace:
            starts.append((prompt, kwargs))
            return execution

        async def get(self, execution_id: str, actor: Principal) -> SimpleNamespace:
            gets.append((execution_id, actor))
            return execution

    persistence = object()
    service = SimpleNamespace(
        acquire_dependency_hold=AsyncMock(return_value=True),
        inspect=AsyncMock(return_value="view"),
    )
    operations = SimpleNamespace(service=object(), ensure_open=Mock())
    captures = SimpleNamespace(record_invocation=AsyncMock())
    port = Port(
        persistence=persistence, compiled=SimpleNamespace(spec=binding.agent_spec),
        _binding_contract=None, _compiler=None, _service=service, _sessions=None,
        _operations=operations, watch_tree=None, resolve_binding=None,
        default_principal=principal, correlation={}, _captures=captures,
    )
    task = Task.from_agent("agent-task", SimpleNamespace(execution_port=port))
    def unexpected_decode(*args, **kwargs):
        raise AssertionError("admitted binding must not round-trip through its durable reader")

    monkeypatch.setattr(AgentBindingContract, "from_payload", unexpected_decode)
    admissions = SimpleNamespace(get=AsyncMock(return_value=SimpleNamespace(
        graph_id="graph", budget_scope_id=None, tool_effects="live",
    )))
    executor = None

    def node_executor() -> SimpleNamespace:
        assert executor is not None
        return executor

    ports = {}
    bound = AgentTaskRunner.from_task(
        task, persistence=persistence, task_admissions=admissions, budgets=None,
        materializer=None, node_executor=node_executor, execution_ports=ports,
    )
    runner = bound.runner
    assert reads == ["binding", "binding"]
    operations.ensure_open.assert_called_once()
    assert runner.execution_port is port
    assert runner._binding_digest == binding.binding_digest
    assert bound.contract == task.contract
    runner.validate_binding(persistence, bound)
    invocation = TaskNodeInvocation(
        TaskNode("node", input=AgentTaskInput("prompt")), "graph", principal, {}, {},
    )
    result = await runner._start_execution(
        invocation, "prompt", files=(), session_id=None, planning=False,
        thinking=False, idempotency_key="key", dependency_hold_id="hold",
    )
    assert result is execution
    assert reads == ["binding", "binding"]
    assert starts[0][1]["principal"] is principal
    assert starts[0][1]["requires_task_invocation_capture"] is True
    admissions.get.assert_awaited_once_with("graph", tenant_id="tenant")
    assert ports == {"execution": port}
    assert await runner._get_execution("execution", principal) is execution
    assert gets == [("execution", principal)]
    assert await runner._acquire_execution_hold("execution", principal, "hold") is None
    service.acquire_dependency_hold.assert_awaited_once_with(
        "execution", tenant_id="tenant", hold_id="hold",
    )
    assert await runner._inspect_execution("execution", principal) == "view"
    await runner._capture_invocation(execution, "execution", invocation)
    captures.record_invocation.assert_awaited_once_with("execution", invocation)
    executor = SimpleNamespace(restore_prepared_agent_prompt=AsyncMock(return_value="late"))
    assert runner._node_executor() is executor


@pytest.mark.asyncio
@pytest.mark.parametrize("capture", ("disabled", "failure", "cancelled"))
async def test_invocation_capture_preserves_optional_owner_and_failure(capture: str) -> None:
    principal = Principal("caller", "tenant", "service")
    invocation = TaskNodeInvocation(
        TaskNode("node", input=AgentTaskInput("prompt")), "graph", principal, {}, {},
    )
    error = asyncio.CancelledError() if capture == "cancelled" else AIError(ErrorCode.STORAGE_UNAVAILABLE)
    captures = None if capture == "disabled" else SimpleNamespace(record_invocation=AsyncMock(side_effect=error))
    port = AgentExecutionPort(
        persistence=None, compiled=None, _binding_contract=None, _compiler=None,
        _service=None, _sessions=None, _operations=None, watch_tree=None, resolve_binding=None,
        default_principal=principal, correlation={}, _captures=captures,
    )
    if capture == "disabled":
        assert await port.record_invocation("execution", invocation) is None
    else:
        with pytest.raises(type(error)) as raised:
            await port.record_invocation("execution", invocation)
        assert raised.value is error
        captures.record_invocation.assert_awaited_once_with("execution", invocation)


@pytest.mark.parametrize("same_owner", (False, True))
@pytest.mark.parametrize("closed", (False, True))
def test_producer_binding_checks_identity_before_open_state(same_owner: bool, closed: bool) -> None:
    class Owner:
        def __eq__(self, other: object) -> bool:
            raise AssertionError("producer binding requires identity, not equality")

    owner = Owner()
    failure = AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
    ensure_open = Mock(side_effect=failure if closed else None)
    port = AgentExecutionPort(
        persistence=owner, compiled=None, _binding_contract=None, _compiler=None,
        _service=object(), _sessions=None,
        _operations=SimpleNamespace(service=object(), ensure_open=ensure_open),
        watch_tree=None, resolve_binding=None, default_principal=None,
        correlation={}, _captures=None,
    )
    candidate = owner if same_owner else Owner()
    if not same_owner or closed:
        with pytest.raises(AIError) as raised:
            port.validate_persistence(candidate)
        if not same_owner:
            assert raised.value.code is ErrorCode.RUNTIME_SERVICE_MISMATCH
        else:
            assert raised.value is failure
    else:
        assert port.validate_persistence(candidate) is None
    assert ensure_open.call_count == int(same_owner)


@pytest.mark.asyncio
async def test_agent_port_reads_controls_and_handoff_retain_the_producer() -> None:
    from linktools.ai.execution import CancelExecutionRequest
    from linktools.ai.task.engine._reads import TaskExecutionReads

    actor = Principal("caller", "tenant", "service")
    view = SimpleNamespace(binding_kind="agent", root_execution_id="root")
    service = SimpleNamespace(
        inspect=AsyncMock(return_value=view), result=AsyncMock(return_value="result"),
        cancel=AsyncMock(return_value="cancelled"), acquire_dependency_hold=AsyncMock(return_value=True),
        release_dependency_hold=AsyncMock(), request_terminal_handoff=AsyncMock(),
    )
    port = AgentExecutionPort(
        persistence=None, compiled=None, _binding_contract=None, _compiler=None,
        _service=service, _sessions=None, _operations=SimpleNamespace(service=object()),
        watch_tree=None, resolve_binding=None, default_principal=actor, correlation={}, _captures=None,
    )
    tasks = SimpleNamespace(inspect=AsyncMock(return_value=view))
    reads = TaskExecutionReads(tasks, {"execution": port})
    assert await reads.result("execution", principal=actor) == "result"
    service.result.assert_awaited_once_with("execution", principal=actor)
    request = CancelExecutionRequest(actor, "cancel")
    assert await port.cancel("execution", request) == "cancelled"
    service.cancel.assert_awaited_once_with("execution", request)
    assert await reads.acquire_dependency_hold("execution", tenant_id="tenant", hold_id="hold") is True
    await reads.release_dependency_hold("execution", tenant_id="tenant", hold_id="hold")
    await reads.request_terminal_handoff("execution", tenant_id="tenant", terminal_commit=True)
    service.acquire_dependency_hold.assert_awaited_once_with("execution", tenant_id="tenant", hold_id="hold")
    service.release_dependency_hold.assert_awaited_once_with("execution", tenant_id="tenant", hold_id="hold")
    service.request_terminal_handoff.assert_awaited_once_with("execution", tenant_id="tenant", terminal_commit=True)


@pytest.mark.asyncio
async def test_task_history_uses_producer_observation_operations() -> None:
    from linktools.ai.execution import ModelInteractionReadBoundary
    from linktools.ai.task.engine._history import TaskHistory

    actor = Principal("caller", "tenant", "service")
    boundary = ModelInteractionReadBoundary((), (), False, False)
    reader = SimpleNamespace(
        capture_model_interaction_cutoffs=AsyncMock(return_value=boundary),
        read_model_interaction_updates=AsyncMock(return_value=(boundary, ())),
        subscribe_model_interactions=AsyncMock(return_value=None),
    )
    port = AgentExecutionPort(
        persistence=None, compiled=None, _binding_contract=None, _compiler=None,
        _service=object(), _sessions=None, _operations=SimpleNamespace(history=reader),
        watch_tree=None, resolve_binding=None, default_principal=actor, correlation={}, _captures=None,
    )
    execution = SimpleNamespace(inspect=AsyncMock(return_value=SimpleNamespace(binding_kind="agent", root_execution_id="root")))
    history = TaskHistory(execution, {"root": port})
    assert await history.capture_model_interaction_cutoffs("child", principal=actor) is boundary
    assert await history.read_model_interaction_updates("child", principal=actor) == (boundary, ())
    assert await history.subscribe_model_interactions("child", principal=actor) is None
    reader.capture_model_interaction_cutoffs.assert_awaited_once_with("child", principal=actor)
    reader.read_model_interaction_updates.assert_awaited_once_with("child", principal=actor, after_cutoffs=(), limit=200)
