#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from linktools.ai.task.engine import TaskEngine
from linktools.ai.task import Task

from linktools.ai.persistence import Persistence
"""Invocation capture storage failures preserve the graph's execution ownership."""
from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import model_features

import asyncio
from contextlib import nullcontext
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from linktools.ai.core import ExecutionStatus, OperationStatus, ResourceKind, TaskStatus, service_principal
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import AgentTaskInput, CaptureInputRequest
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.inputs import _input_capture as capture_module
from linktools.ai.persistence.state import StateStore, StoredRecord
from linktools.ai.task import TaskGraph, TaskGraphState, TaskNode, TaskNodeView
from ._runtime_test_helpers import _RuntimeUsageModelBinding, _UsageFunctionModel


class _ControlledModels(_RuntimeUsageModelBinding):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.requests = 0
        self.fail = False

    def materialize(self) -> FunctionModel:
        async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            del messages, info
            self.requests += 1
            self.entered.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            if self.fail:
                raise RuntimeError("model request failed")
            return ModelResponse(parts=[TextPart("completed")])
        return _UsageFunctionModel(respond)


def _agents() -> RuntimeFeatures:
    group = RuntimeFeatures("capture-ownership")
    group.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
    return group


@pytest.mark.asyncio
async def test_invocation_capture_failure_cancels_the_bound_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _ControlledModels()
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    principal = service_principal("default", "owner")
    async with Persistence.open('capture-ownership', storage=storage) as persistence_60, Runtime.open(persistence=persistence_60, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_60, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        capture_state = runtime._state.task.tasks.state_store
        original_publish = capture_module.publish_capture_record

        async def fail_invocation(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
            if store is capture_state and key.startswith("v1/input-capture/invocation/"):
                await models.entered.wait()
                raise AIError(ErrorCode.STORAGE_UNAVAILABLE)
            return await original_publish(store, key=key, **kwargs)

        monkeypatch.setattr(capture_module, "publish_capture_record", fail_invocation)
        task = Task.from_agent("capture.agent", runtime.agents.get())
        run = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("question")),
        )), principal=principal, idempotency_key="source")
        try:
            result = (await run.wait(timeout_seconds=5)).result
            assert result.wait_status is TaskStatus.FAILED
            state = await run.state()
            assert state.node_states[0].execution_id is not None
            assert state.node_states[0].error_code == ErrorCode.STORAGE_UNAVAILABLE.value
            execution = await run.execution("agent")
            await asyncio.wait_for(models.cancelled.wait(), 5)
            assert (await runtime.executions.inspect(execution.execution_id, principal=principal)).status is ExecutionStatus.CANCELLED
            await run.cancel(idempotency_key="cancel")
            assert (await runtime.executions.inspect(execution.execution_id, principal=principal)).status is ExecutionStatus.CANCELLED
            with pytest.raises(AIError) as missing:
                await runtime_engine.inputs.capture_input(execution.execution_id,
                    CaptureInputRequest(principal, "failed-input"))
            assert missing.value.code is ErrorCode.INPUT_CAPTURE_UNAVAILABLE
            # Durable terminal observation does not drain the local scheduler.
            await runtime_engine.close()
            record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=principal.tenant_id)
            assert record.dependency_hold_ids == ()
            assert models.requests == 1
        finally:
            models.release.set()
    async with Persistence.open('capture-ownership', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_95, Runtime.open(persistence=persistence_95, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_95, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        with pytest.raises(AIError) as missing:
            await runtime_engine.inputs.capture_input(execution.execution_id, CaptureInputRequest(principal, "failed-input"))
        assert missing.value.code is ErrorCode.INPUT_CAPTURE_UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("release_fails", (False, True))
async def test_terminal_capture_failure_quiescence_finishes_dependency_hold_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_fails: bool,
) -> None:
    models = _ControlledModels()
    principal = service_principal("default", "owner")
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    verified = False
    source_group = None
    launcher = None
    try:
        with pytest.raises(AIError) if release_fails else nullcontext():
            async with Runtime.open("capture-hold-release", storage=storage,
                                    features=model_features(models, _agents())) as runtime:
                source_group = runtime._state.execution.executions.state_store.storage_group
                engine = await runtime.tasks.create(Task.from_agent("capture.agent", runtime.agents.get()))
                capture_state = engine.persistence.task.tasks.state_store
                original_publish = capture_module.publish_capture_record
                release_entered, release_allowed = asyncio.Event(), asyncio.Event()
                quiesce_entered, quiesce_allowed = asyncio.Event(), asyncio.Event()
                cancel_requested, quiesced = asyncio.Event(), asyncio.Event()
                launcher = engine._launcher
                original_release = runtime._execution_service.release_dependency_hold
                original_quiesce = launcher._quiesce_node_owned

                async def fail_invocation(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
                    if store is capture_state and key.startswith("v1/input-capture/invocation/"):
                        await models.entered.wait()
                        raise AIError(ErrorCode.STORAGE_UNAVAILABLE)
                    return await original_publish(store, key=key, **kwargs)

                async def pause_release(*args: object, **kwargs: object) -> None:
                    release_entered.set()
                    await release_allowed.wait()
                    if release_fails:
                        raise AIError(ErrorCode.STORAGE_UNAVAILABLE)
                    await original_release(*args, **kwargs)

                async def pause_quiesce(*args: object, **kwargs: object) -> None:
                    await release_entered.wait()
                    inflight = args[3]
                    original_cancel = inflight.task.cancel

                    def observe_cancel(msg: object = None) -> bool:
                        result = original_cancel(msg)
                        cancel_requested.set()
                        return result

                    monkeypatch.setattr(inflight.task, "cancel", observe_cancel)
                    quiesce_entered.set()
                    await quiesce_allowed.wait()
                    try:
                        await original_quiesce(*args, **kwargs)
                    finally:
                        quiesced.set()

                monkeypatch.setattr(capture_module, "publish_capture_record", fail_invocation)
                # Fault the shared retention owner, including terminal-graph
                # compensation, not just the launcher's first release attempt.
                monkeypatch.setattr(runtime._execution_service, "release_dependency_hold", pause_release)
                monkeypatch.setattr(launcher, "_quiesce_node_owned", pause_quiesce)
                run = await engine.start(TaskGraph("source", (
                    TaskNode("agent", task=engine.definitions[0], input=AgentTaskInput("question")),
                )), principal=principal, idempotency_key="source")
                try:
                    # Reaching this barrier includes launching the model and
                    # persisting the terminal graph, not just in-process cleanup.
                    await asyncio.wait_for(quiesce_entered.wait(), 30)
                    # Observe terminal metadata without triggering another cleanup
                    # consumer while all release attempts are held at the barrier.
                    assert (await run.state()).wait_status is TaskStatus.FAILED
                    quiesce_allowed.set()
                    await asyncio.wait_for(cancel_requested.wait(), 5)
                    release_allowed.set()
                    await asyncio.wait_for(quiesced.wait(), 5)
                    execution = await run.execution("agent")
                    record = await engine.persistence.execution.executions.get(
                        execution.execution_id, tenant_id=principal.tenant_id,
                    )
                    assert record.status is ExecutionStatus.CANCELLED
                    assert record.dependency_hold_ids == (("task:source:agent",) if release_fails else ())
                    assert models.requests == 1
                    if release_fails:
                        graph_run = launcher._graphs[(principal.tenant_id, "source")]
                        await asyncio.gather(graph_run.task, return_exceptions=True)
                        assert launcher.graph_failure("source", tenant_id=principal.tenant_id).code is ErrorCode.STORAGE_UNAVAILABLE
                        with pytest.raises(AIError) as cleanup_error:
                            await engine.close()
                        assert cleanup_error.value.code is ErrorCode.STORAGE_UNAVAILABLE
                        assert launcher.owns_graph("source", tenant_id=principal.tenant_id)
                    else:
                        await engine.close()
                    verified = True
                finally:
                    quiesce_allowed.set()
                    release_allowed.set()
                    models.release.set()
    finally:
        if release_fails and source_group is not None:
            # A permanent hold-release fault intentionally keeps the Runtime
            # close boundary failed; settle its workers before disposing the
            # test-owned database, without erasing that failure or its holds.
            if launcher is not None:
                assert all(run.task is None or run.task.done()
                           for run in tuple(launcher._graphs.values()))
            await runtime._close_agent()
            await source_group.close()
            await source_group.context.close()
            assert source_group.context.closed
    assert verified


@pytest.mark.asyncio
@pytest.mark.parametrize("release_fails", (False, True))
async def test_dependency_hold_release_preserves_failure_and_repeated_cancellation(
    release_fails: bool,
) -> None:
    from linktools.ai.task._local import LocalTaskGraphLauncher

    entered, allowed, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    failure = AIError(ErrorCode.STORAGE_UNAVAILABLE)

    async def release(execution_id: str, *, tenant_id: str, hold_id: str) -> None:
        assert (execution_id, tenant_id, hold_id) == ("execution", "tenant", "hold")
        entered.set()
        await allowed.wait()
        finished.set()
        if release_fails:
            raise failure

    class Repository:
        async def get_node_states(self, graph_id: str, node_ids: tuple[str, ...], *, tenant_id: str) -> tuple[TaskNodeView, ...]:
            assert (graph_id, node_ids, tenant_id) == ("graph", ("node",), "tenant")
            node = TaskNodeView("graph", "node", (), TaskStatus.SUCCEEDED, None, 1, None,
                                "a" * 64, None, None, execution_id="execution")
            return (node,)

    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._repository = Repository()
    launcher._hold_cleanup_failure = None
    launcher._release_execution_hold = release
    cleanup = asyncio.create_task(launcher._finish_execution_hold(
        "execution", tenant_id="tenant", hold_id="hold",
        graph_id="graph", node_id="node", expected_fence=1,
    ))
    await asyncio.wait_for(entered.wait(), 5)
    try:
        for _ in range(2):
            cleanup.cancel()
            await asyncio.sleep(0)
            assert not cleanup.done()
        allowed.set()
        if release_fails:
            with pytest.raises(AIError) as caught:
                await cleanup
            assert caught.value is failure
        else:
            with pytest.raises(asyncio.CancelledError):
                await cleanup
        assert finished.is_set()
    finally:
        allowed.set()
        await asyncio.gather(cleanup, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("release_before_recovery", [False, True])
async def test_capture_cleanup_failure_recovers_the_same_execution_and_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_before_recovery: bool,
) -> None:
    models = _ControlledModels()
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    principal = service_principal("default", "owner")
    async with Persistence.open('capture-recovery', storage=storage) as persistence_110, Runtime.open(persistence=persistence_110, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_110, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        capture_state = runtime._state.task.tasks.state_store
        original_publish = capture_module.publish_capture_record
        original_cancel = runtime._execution_service.cancel

        async def fail_invocation(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
            if store is capture_state and key.startswith("v1/input-capture/invocation/"):
                await models.entered.wait()
                raise AIError(ErrorCode.STORAGE_UNAVAILABLE)
            return await original_publish(store, key=key, **kwargs)

        async def fail_cancel(*args: object, **kwargs: object) -> object:
            raise AIError(ErrorCode.STORAGE_UNAVAILABLE)

        monkeypatch.setattr(capture_module, "publish_capture_record", fail_invocation)
        monkeypatch.setattr(runtime._execution_service, "cancel", fail_cancel)
        task = Task.from_agent("capture.agent", runtime.agents.get())
        run = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("question")),
        )), principal=principal, idempotency_key="source")
        try:
            assert (await run.wait(timeout_seconds=5)).result.wait_status is TaskStatus.RECOVERY_REQUIRED
            state = await run.state()
            assert state.node_states[0].execution_id is not None
            assert state.node_states[0].safe_error_details["phase"] == "task_invocation_capture_cancel"
            execution = await run.execution("agent")
            assert (await runtime.executions.inspect(execution.execution_id, principal=principal)).status is ExecutionStatus.STARTED
            before = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=principal.tenant_id)
            assert before.requires_task_invocation_capture
            before_head = await runtime._state.execution.executions.get(execution.execution_id,
                tenant_id=principal.tenant_id)
            with pytest.raises(AIError) as pending:
                await runtime_engine.inputs.capture_input(execution.execution_id,
                    CaptureInputRequest(principal, "recovered-input"))
            assert pending.value.code is ErrorCode.INPUT_CAPTURE_UNAVAILABLE
            monkeypatch.setattr(capture_module, "publish_capture_record", original_publish)
            monkeypatch.setattr(runtime._execution_service, "cancel", original_cancel)
            with pytest.raises(AIError) as active:
                await runtime.executions.recover(execution.execution_id, principal=principal)
            assert active.value.code is ErrorCode.STORAGE_CONFLICT
            if release_before_recovery:
                models.release.set()
            await asyncio.wait_for(run.recover(idempotency_key="recover"), 5)
            assert models.requests == 1
            recovered_head = await runtime._state.execution.executions.get(execution.execution_id,
                tenant_id=principal.tenant_id)
            assert recovered_head.producer_generation == before_head.producer_generation
            assert recovered_head.producer_claim_id == before_head.producer_claim_id
            assert await runtime._state.execution.operations.list_pending(
                ResourceKind.EXECUTION, execution.execution_id, tenant_id=principal.tenant_id,
                states=frozenset(OperationStatus), limit=10,
            ) == ()
            models.release.set()
            assert (await run.wait(timeout_seconds=5)).result.wait_status is TaskStatus.SUCCEEDED
            assert (await run.execution("agent")).execution_id == execution.execution_id
            assert await run.result("agent") == {"text": "completed"}
            captured = await runtime_engine.inputs.capture_input(execution.execution_id,
                CaptureInputRequest(principal, "recovered-input"))
            invocation = await runtime_engine.inputs.task_input(captured, principal=principal)
            assert invocation.source_execution_id == execution.execution_id
            assert models.requests == 1
        finally:
            models.release.set()


@pytest.mark.asyncio
async def test_graph_cancel_during_invocation_capture_cancels_the_owned_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _ControlledModels()
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    principal = service_principal("default", "owner")
    async with Persistence.open('capture-cancel', storage=storage) as persistence_182, Runtime.open(persistence=persistence_182, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_182, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        capture_state = runtime._state.task.tasks.state_store
        original_publish = capture_module.publish_capture_record
        capture_started = asyncio.Event()

        async def pause_invocation(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
            if store is capture_state and key.startswith("v1/input-capture/invocation/") and not capture_started.is_set():
                capture_started.set()
                await asyncio.Event().wait()
            return await original_publish(store, key=key, **kwargs)

        monkeypatch.setattr(capture_module, "publish_capture_record", pause_invocation)
        task = Task.from_agent("capture.agent", runtime.agents.get())
        run = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("question")),
        )), principal=principal, idempotency_key="source")
        try:
            await asyncio.wait_for(capture_started.wait(), 5)
            await asyncio.wait_for(models.entered.wait(), 5)
            state = await run.state()
            assert state.node_states[0].execution_id is not None
            execution = await run.execution("agent")
            assert (await run.cancel(idempotency_key="cancel")).status is TaskStatus.CANCELLED
            await asyncio.wait_for(models.cancelled.wait(), 5)
            assert (await runtime.executions.inspect(execution.execution_id, principal=principal)).status is ExecutionStatus.CANCELLED
            captured = await runtime_engine.inputs.capture_input(execution.execution_id,
                CaptureInputRequest(principal, "cancelled-input"))
            invocation = await runtime_engine.inputs.task_input(captured, principal=principal)
            assert invocation.source_execution_id == execution.execution_id
        finally:
            models.release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_failure", [False, True])
async def test_terminal_agent_task_keeps_its_invocation_capture(
    tmp_path: Path, model_failure: bool,
) -> None:
    models = _ControlledModels()
    models.fail = model_failure
    models.release.set()
    principal = service_principal("default", "owner")
    async with Persistence.open('capture-terminal', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_224, Runtime.open(persistence=persistence_224, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_224, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        task = Task.from_agent("capture.agent", runtime.agents.get())
        run = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("question")),
        )), principal=principal, idempotency_key="source")
        assert (await run.wait(timeout_seconds=5)).result.wait_status is (TaskStatus.FAILED if model_failure else TaskStatus.SUCCEEDED)
        execution = await run.execution("agent")
        captured = await runtime_engine.inputs.capture_input(execution.execution_id,
            CaptureInputRequest(principal, "terminal-input"))
        invocation = await runtime_engine.inputs.task_input(captured, principal=principal)
        assert invocation.source_execution_id == execution.execution_id


@pytest.mark.asyncio
async def test_graph_cancel_waits_for_capture_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _ControlledModels()
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    principal = service_principal("default", "owner")
    async with Persistence.open('capture-cleanup', storage=storage) as persistence_245, Runtime.open(persistence=persistence_245, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_245, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        capture_state = runtime._state.task.tasks.state_store
        original_publish = capture_module.publish_capture_record
        original_cancel = runtime._execution_service.cancel
        cleanup_entered = asyncio.Event()
        cleanup_release = asyncio.Event()
        cancellation_delivered = asyncio.Event()
        capture_owner: asyncio.Task[object] | None = None
        failed = False

        async def fail_invocation_once(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
            nonlocal failed, capture_owner
            if store is capture_state and key.startswith("v1/input-capture/invocation/") and not failed:
                failed = True
                capture_owner = asyncio.current_task()
                await models.entered.wait()
                raise AIError(ErrorCode.STORAGE_UNAVAILABLE)
            return await original_publish(store, key=key, **kwargs)

        async def pause_cancel(*args: object, **kwargs: object) -> object:
            cleanup_entered.set()
            await cleanup_release.wait()
            return await original_cancel(*args, **kwargs)

        monkeypatch.setattr(capture_module, "publish_capture_record", fail_invocation_once)
        monkeypatch.setattr(runtime._execution_service, "cancel", pause_cancel)
        task = Task.from_agent("capture.agent", runtime.agents.get())
        run = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("question")),
        )), principal=principal, idempotency_key="source")
        try:
            await asyncio.wait_for(cleanup_entered.wait(), 30)
            execution = await run.execution("agent")
            assert capture_owner is not None
            original_owner_cancel = capture_owner.cancel

            def observe_cancel(msg: object = None) -> bool:
                requested = original_owner_cancel(msg)
                if requested:
                    cancellation_delivered.set()
                return requested

            monkeypatch.setattr(capture_owner, "cancel", observe_cancel)
            cancellation = asyncio.create_task(run.cancel(idempotency_key="cancel"))
            await asyncio.wait_for(cancellation_delivered.wait(), 30)
            assert not cancellation.done()
            assert not models.cancelled.is_set()
            cleanup_release.set()
            assert (await asyncio.wait_for(cancellation, 30)).status is TaskStatus.CANCELLED
            assert models.cancelled.is_set()
            assert (await runtime.executions.inspect(execution.execution_id, principal=principal)).status is ExecutionStatus.CANCELLED
            assert models.requests == 1
        finally:
            cleanup_release.set()
            models.release.set()


@pytest.mark.asyncio
async def test_invocation_capture_holds_terminal_execution_until_handoff_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _ControlledModels()
    models.release.set()
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    principal = service_principal("default", "owner")
    async with Persistence.open('capture-hold', storage=storage) as persistence_310, Runtime.open(persistence=persistence_310, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_310, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        capture_state = runtime._state.task.tasks.state_store
        original_publish = capture_module.publish_capture_record
        capture_started = asyncio.Event()
        capture_release = asyncio.Event()

        async def pause_invocation(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
            if store is capture_state and key.startswith("v1/input-capture/invocation/"):
                capture_started.set()
                await capture_release.wait()
            return await original_publish(store, key=key, **kwargs)

        monkeypatch.setattr(capture_module, "publish_capture_record", pause_invocation)
        task = Task.from_agent("capture.agent", runtime.agents.get())
        run = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("question")),
        )), principal=principal, idempotency_key="source")
        try:
            await asyncio.wait_for(capture_started.wait(), 5)
            execution = await run.execution("agent")
            assert (await runtime.executions.wait(execution.execution_id, principal=principal)).result.status is ExecutionStatus.SUCCEEDED
            assert (await runtime.executions.inspect(execution.execution_id, principal=principal)).status is ExecutionStatus.SUCCEEDED
            record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=principal.tenant_id)
            assert record.dependency_hold_ids
            capture_release.set()
            assert (await run.wait(timeout_seconds=5)).result.wait_status is TaskStatus.SUCCEEDED
            assert await run.result("agent") == {"text": "completed"}
            record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=principal.tenant_id)
            assert record.dependency_hold_ids == ()
        finally:
            capture_release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("invocation_written,session_id", [(False, None), (True, None), (False, "source-session")])
async def test_pending_invocation_capture_preserves_complete_replay_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invocation_written: bool, session_id: str | None,
) -> None:
    from linktools.ai.core import TenantAuthorizationPolicy
    from linktools.ai.inputs import AgentTaskInputContext
    from linktools.ai.session import CreateSessionRequest
    from linktools.ai.task import Task, TaskNodeContext

    models = _ControlledModels()
    models.release.set()
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    principal = service_principal("default", "owner")
    projections = []
    producer_ran = asyncio.Event()

    async def produce(context: TaskNodeContext[None]) -> str:
        producer_ran.set()
        return "Hello"

    async def project(context: AgentTaskInputContext) -> str:
        greeting = await context.result("greeting")
        projections.append((context.input["name"], greeting))
        return greeting + " " + context.input["name"]

    producer = Task("capture.greeting", produce, effect_policy="none")

    class HostAuthorization(TenantAuthorizationPolicy):
        pass

    features = _agents()
    if session_id is not None:
        configure_execution(features, retain_history=True)
    authorization = HostAuthorization() if session_id is not None else None
    async with (
        Persistence.open("capture-ready", storage=storage) as persistence,
        Runtime.open(persistence=persistence, features=model_features(models, features), authorization=authorization) as runtime,
        TaskEngine.open(persistence=persistence, context=runtime.context,
                        authorization=runtime._execution_service._authorization) as runtime_engine,
    ):
        if session_id is not None:
            await runtime.sessions.create(CreateSessionRequest(principal, session_id, "create-session"))
        task = Task.from_agent("capture.agent", runtime.agents.get(), build_input=project)
        engine = runtime_engine.with_definitions(producer, task)
        capture_state = runtime._state.task.tasks.state_store
        original_publish = capture_module.publish_capture_record
        entered, release = asyncio.Event(), asyncio.Event()

        async def pause_invocation(store: StateStore, *, key: str, **kwargs: object) -> StoredRecord:
            if store is capture_state and key.startswith("v1/input-capture/invocation/") and producer_ran.is_set():
                result = await original_publish(store, key=key, **kwargs) if invocation_written else None
                entered.set()
                await release.wait()
                if invocation_written:
                    assert result is not None
                    return result
            return await original_publish(store, key=key, **kwargs)

        monkeypatch.setattr(capture_module, "publish_capture_record", pause_invocation)
        run = await engine.start(TaskGraph("source", (
            TaskNode("greeting", task=producer),
            TaskNode("agent", ("greeting",), task=task,
                     input=AgentTaskInput(parameters={"name": "Ada"}, session_id=session_id)),
        )),
            principal=principal, idempotency_key="source")
        request = CaptureInputRequest(principal, "same-input")
        try:
            await asyncio.wait_for(entered.wait(), 30)
            execution = await run.execution("agent")
            if session_id is None:
                assert (await asyncio.wait_for(execution.wait(), 30)).result.status is ExecutionStatus.SUCCEEDED
            else:
                # Attached Graph dispatch requires the original invocation to be durable first.
                assert not models.entered.is_set()
                head = await runtime.executions.inspect(execution.execution_id, principal=principal)
                assert head.status is ExecutionStatus.STARTED
            if invocation_written:
                early = await runtime_engine.inputs.capture_input(execution.execution_id, request)
            else:
                for _ in range(2):
                    with pytest.raises(AIError) as pending:
                        await runtime_engine.inputs.capture_input(execution.execution_id, request)
                    assert pending.value.code is ErrorCode.INPUT_CAPTURE_UNAVAILABLE
        finally:
            release.set()
        assert (await run.wait(timeout_seconds=30)).result.wait_status is TaskStatus.SUCCEEDED
        monkeypatch.setattr(capture_module, "publish_capture_record", original_publish)
        capture = await runtime_engine.inputs.capture_input(execution.execution_id, request)
        assert await runtime_engine.inputs.capture_input(execution.execution_id, request) == capture
        if invocation_written:
            assert early == capture
        value = await runtime_engine.inputs.read_agent(capture, principal=principal)
        assert value.prompt == "Hello Ada"
        assert value.task_input.original_input["parameters"] == {"name": "Ada"}
        assert tuple(item.name for item in value.task_input.dependencies) == ("greeting",)
        for mode in ("fixed_input", "reproject_input"):
            captured = await runtime_engine.inputs.task_input(capture, principal=principal, input_mode=mode)
            assert await runtime_engine.inputs.read_dependency(captured, "greeting", principal=principal) == "Hello"
            replay = await engine.start(TaskGraph(mode, (TaskNode("agent", task=task, input_capture=captured),)),
                principal=principal, idempotency_key=mode)
            assert (await replay.wait(timeout_seconds=30)).result.wait_status is TaskStatus.SUCCEEDED
            assert projections == [("Ada", "Hello")] * (1 if mode == "fixed_input" else 2)


@pytest.mark.asyncio
async def test_standalone_agent_capture_accepts_unrelated_execution_holds(tmp_path: Path) -> None:
    models = _ControlledModels()
    principal = service_principal("default", "owner")
    async with Persistence.open('standalone-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_431, Runtime.open(persistence=persistence_431, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_431, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        execution = await runtime.agents.get().start("standalone input", principal=principal)
        await asyncio.wait_for(models.entered.wait(), 30)
        holds = ("task-ref:dependency", "input-capture:reader")
        for hold_id in holds:
            await runtime._execution_service.acquire_dependency_hold(execution.execution_id,
                tenant_id=principal.tenant_id, hold_id=hold_id)
        try:
            models.release.set()
            assert (await asyncio.wait_for(execution.wait(), 30)).result.status is ExecutionStatus.SUCCEEDED
            capture = await runtime_engine.inputs.capture_input(execution.execution_id,
                CaptureInputRequest(principal, "standalone-input"))
            value = await runtime_engine.inputs.read_agent(capture, principal=principal)
            assert value.prompt == "standalone input"
            assert value.task_input is None
        finally:
            for hold_id in holds:
                await runtime._execution_service.release_dependency_hold(execution.execution_id,
                    tenant_id=principal.tenant_id, hold_id=hold_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_execution", [False, True])
async def test_invocation_capture_requirement_is_durable_and_idempotent(
    tmp_path: Path, agent_execution: bool,
) -> None:
    from dataclasses import replace

    from linktools.ai.execution import ExecutionRequest
    from linktools.ai.execution import ExecutionHandle
    from linktools.ai.persistence.codec import decode_domain, encode_domain
    from linktools.ai.persistence.contracts import ExecutionRecord
    from linktools.ai.task import TaskBindingContract

    models = _ControlledModels()
    models.release.set()
    principal = service_principal("default", "owner")
    execution_id = None
    for reopened in (False, True):
        storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
        async with Persistence.open('capture-contract', storage=storage) as persistence_472, Runtime.open(persistence=persistence_472, features=model_features(models, _agents())) as runtime, TaskEngine.open(persistence=persistence_472, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
            agent = runtime.agents.get()
            binding = runtime._compiler.bind(runtime._compiled_agent(agent.id, agent.revision, agent.compiled))
            request = ExecutionRequest("source", principal, "source", None, "run", False, False)
            task_binding = TaskBindingContract("capture.native", 1, "none", {"kind": "json"}, None, 1, 0)

            async def start(required: bool) -> "ExecutionHandle":
                if agent_execution:
                    return await runtime._execution_service.start(binding.binding_digest, request,
                        binding_contract=binding.binding_contract, requires_task_invocation_capture=required)
                return await runtime_engine._execution_service.start_task(task_binding, principal=principal,
                    input={"source": True}, idempotency_key="source", correlation={},
                    requires_task_invocation_capture=required)

            execution = await start(True)
            assert await start(True) == execution
            if agent_execution:
                assert await runtime._execution_service.resolve_existing(binding.binding_digest, request,
                    binding_contract=binding.binding_contract, requires_task_invocation_capture=True) == execution
                with pytest.raises(AIError) as changed_resolution:
                    await runtime._execution_service.resolve_existing(binding.binding_digest, request,
                        binding_contract=binding.binding_contract)
                assert changed_resolution.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
            if reopened:
                assert execution.execution_id == execution_id
            execution_id = execution.execution_id
            with pytest.raises(AIError) as changed:
                await start(False)
            assert changed.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
            if agent_execution:
                assert (await runtime.executions.wait(execution_id, principal=principal,
                    timeout_seconds=30)).result.status is ExecutionStatus.SUCCEEDED
            elif not reopened:
                await runtime_engine._execution_service.complete_task(execution_id, principal=principal, output="completed")
            record = await runtime._state.execution.executions.get(execution_id, tenant_id=principal.tenant_id)
            assert record.requires_task_invocation_capture is True
            assert record.dependency_hold_ids == ()
            assert decode_domain(encode_domain(record), ExecutionRecord) == record
            independent = replace(record, requires_task_invocation_capture=False)
            assert decode_domain(encode_domain(independent), ExecutionRecord) == independent
            malformed = encode_domain(record)
            malformed["fields"]["requires_task_invocation_capture"] = "true"
            with pytest.raises(AIError) as invalid:
                decode_domain(malformed, ExecutionRecord)
            assert invalid.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
            with pytest.raises(AIError) as unavailable:
                await runtime_engine.inputs.capture_input(execution_id, CaptureInputRequest(principal, "input"))
            assert unavailable.value.code is ErrorCode.INPUT_CAPTURE_UNAVAILABLE
    assert models.requests == (1 if agent_execution else 0)


@pytest.mark.asyncio
async def test_agent_task_retry_and_fork_capture_their_independent_input(tmp_path: Path) -> None:
    models = _ControlledModels()
    models.release.set()
    principal = service_principal("default", "owner")
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    features = _agents()
    configure_execution(features, retain_history=True)
    async with Persistence.open('capture-lineage', storage=storage) as persistence_531, Runtime.open(persistence=persistence_531, features=model_features(models, features)) as runtime, TaskEngine.open(persistence=persistence_531, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        task = Task.from_agent("capture.agent", runtime.agents.get())
        source = await runtime_engine.with_definitions(task).start(TaskGraph("source", (
            TaskNode("agent", task=task, input=AgentTaskInput("source input")),
        )), principal=principal, idempotency_key="source")
        assert (await source.wait(timeout_seconds=30)).result.wait_status is TaskStatus.SUCCEEDED
        execution = await source.execution("agent")
        for name, start in (("retry", execution.retry), ("fork", execution.fork)):
            independent = await start(name + " input", idempotency_key=name)
            assert (await asyncio.wait_for(independent.wait(), 30)).result.status is ExecutionStatus.SUCCEEDED
            captured = await runtime_engine.inputs.capture_input(independent.execution_id,
                CaptureInputRequest(principal, name, "clean"))
            value = await runtime_engine.inputs.read_agent(captured, principal=principal)
            assert value.prompt == name + " input"
            assert value.task_input is None
