#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Focused regressions for durable composition and close ownership."""
from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
from linktools.ai.model import create_model_binding

from linktools.ai.persistence import Persistence
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from linktools.ai.agent import AgentBindingContract, AgentCompiler, bind_output
from linktools.ai.capability import CapabilityContribution
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import (
    AuthorizationAction,
    ExecutionStatus,
    Page,
    Principal,
    ResourceKind,
    ResourceRef,
    TaskStatus,
    TenantAuthorizationPolicy,
)
from linktools.ai.errors import AIError, ErrorCode

from linktools.ai.persistence import PersistencePlan, PersistenceStorage
from linktools.ai.runtime._factory import _RuntimeCloseCoordinator
from linktools.ai.runtime._execution import (
    _ExecutionRuntimeBridge,
)
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.runtime._execution_buffer import _ExecutionPayloadBuffer
from linktools.ai.runtime._pending_turn import _PendingExecutionTurns
from linktools.ai.execution.events import LiveExecutionEventBroker
from linktools.ai.persistence.durability import (
    CommitObservation,
    DurableCommitState,
    run_durable_commit,
)
from linktools.ai.persistence._materializer import _RuntimeObjectRouter
from linktools.ai.persistence._plan import PersistenceDomain
from linktools.ai.persistence._staging_step_archive import InMemoryStepArchive, StagingAgentRunStore
from linktools.ai.persistence._retention import RuntimeRetentionController
from linktools.ai.persistence.runs import RuntimeAgentRunStore
from linktools.ai.spec import AgentSpec
from linktools.ai.storage import FilesystemObjectStore, InMemoryCacheBackend, SqlObjectStore, StorageRoute, StoredPayload
from linktools.ai.task import (
    DefaultTaskGraphService,
    TaskEvent,
    TaskEventType,
    TaskGraphState,
    TaskNode,
    TaskNodeView,
    open_local_task_graph_service,
)
from pydantic import BaseModel
from pydantic_ai.capabilities import AbstractCapability
from sqlalchemy.ext.asyncio import create_async_engine

from .test_execution_result_read_io import _seed as _seed_result, _service as _result_service


class _RegisteredOutput(BaseModel):
    value: str


class _RecursiveOutput(BaseModel):
    child: "_RecursiveOutput | None" = None


_RecursiveOutput.model_rebuild()


class _RegisteredCapability(AbstractCapability[None]):
    id = "durable-contract-capability"


def _compiler(
    *,
    candidates: tuple[CapabilityContribution[object], ...] = (),
) -> AgentCompiler:
    return AgentCompiler(
        models={"default": create_model_binding(api='openai', model="gpt-test")},
        candidates=candidates,
        agents={"durable-contract": _spec()},
    )


def _spec() -> AgentSpec:
    return AgentSpec("durable-contract", model="default")


def test_custom_output_restore_uses_persisted_schema() -> None:
    compiler = _compiler()
    definition = compiler.compile(_spec())
    binding = compiler.bind(definition, output=_RegisteredOutput)
    binding_contract = binding.binding_contract
    assert binding_contract.output_schema == binding.output_binding.schema_definition

    restored = _compiler().restore(binding_contract)
    assert restored.binding_contract == binding_contract
    assert restored.output_type is not _RegisteredOutput


def test_custom_output_restore_requires_complete_persisted_schema() -> None:
    compiler = _compiler()
    binding = compiler.bind(compiler.compile(_spec()), output=_RegisteredOutput)
    binding_contract = binding.binding_contract
    fresh = _compiler()

    missing_payload = binding_contract.to_payload()
    missing_payload.pop("output_schema")
    with pytest.raises(AIError) as missing_error:
        AgentBindingContract.from_payload(missing_payload)
    assert missing_error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR

    changed_schema = dict(binding_contract.output_schema)
    changed_schema["title"] = "PersistedOutput"
    changed = replace(binding_contract, output_schema=changed_schema)
    restored = fresh.restore(changed)
    assert restored.binding_contract == changed
    assert restored.output_binding.schema_definition == changed_schema

def test_custom_output_rejects_non_durable_schema_at_bind_time() -> None:
    with pytest.raises(AIError) as error:
        bind_output(_RecursiveOutput)
    assert error.value.code is ErrorCode.OUTPUT_CONTRACT_INVALID
    assert error.value.safe_details["reason"] == "schema_definition_reference_cycle"


@pytest.mark.asyncio
async def test_opaque_capability_restore_requires_exact_current_semantic_pin() -> None:
    group = RuntimeFeatures[None]("durable")
    group.capability(_RegisteredCapability(), revision=3, scope="agent")
    candidates = (await group.resolve()).contributions
    compiler = _compiler(candidates=candidates)
    binding = compiler.bind(compiler.compile(_spec()))

    assert (
        _compiler(candidates=candidates).restore(binding.binding_contract).binding_contract
        == binding.binding_contract
    )

    with pytest.raises(AIError) as missing:
        _compiler().restore(binding.binding_contract)
    assert missing.value.code is ErrorCode.AGENT_BINDING_UNAVAILABLE

    changed_group = RuntimeFeatures[None]("changed")
    changed_group.capability(_RegisteredCapability(), revision=4, scope="agent")
    changed_candidates = (await changed_group.resolve()).contributions
    with pytest.raises(AIError) as changed:
        _compiler(candidates=changed_candidates).restore(binding.binding_contract)
    assert changed.value.code is ErrorCode.AGENT_BINDING_UNAVAILABLE


@pytest.mark.asyncio
async def test_durable_commit_cancellation_settles_operation_before_returning() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    owner: set[asyncio.Task[object]] = set()

    async def operation() -> str:
        started.set()
        await release.wait()
        return "committed"

    async def readback() -> object:
        raise AssertionError("readback is not used after a committed operation")

    caller = asyncio.create_task(
        run_durable_commit(operation, readback, background_tasks=owner)
    )
    await started.wait()
    caller.cancel()
    await asyncio.sleep(0)
    assert not caller.done()
    assert len(owner) == 1

    release.set()
    result = await caller
    assert result.state is DurableCommitState.COMMITTED
    assert result.value == "committed"
    assert result.cancelled
    assert owner == set()


@pytest.mark.asyncio
async def test_durable_commit_cancellation_settles_readback_before_unknown() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    owner: set[asyncio.Task[object]] = set()

    async def operation() -> None:
        raise RuntimeError("commit failed")

    async def readback() -> object:
        started.set()
        await release.wait()
        raise RuntimeError("readback failed")

    caller = asyncio.create_task(
        run_durable_commit(operation, readback, background_tasks=owner)
    )
    await started.wait()
    caller.cancel()
    await asyncio.sleep(0)
    assert not caller.done()
    assert len(owner) == 1

    release.set()
    result = await caller
    assert result.state is DurableCommitState.UNRESOLVED
    assert isinstance(result.error, RuntimeError)
    assert result.cancelled
    assert owner == set()


@pytest.mark.asyncio
async def test_durable_commit_cancellation_accepts_committed_readback() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    owner: set[asyncio.Task[object]] = set()

    async def operation() -> None:
        raise RuntimeError("commit response lost")

    async def readback() -> CommitObservation[str]:
        started.set()
        await release.wait()
        return CommitObservation(DurableCommitState.COMMITTED, value="reconciled")

    caller = asyncio.create_task(
        run_durable_commit(operation, readback, background_tasks=owner)
    )
    await started.wait()
    caller.cancel()
    await asyncio.sleep(0)
    assert not caller.done()

    release.set()
    result = await caller
    assert result.state is DurableCommitState.COMMITTED
    assert result.value == "reconciled"
    assert result.cancelled
    assert owner == set()


def _run_store_for_preflight() -> RuntimeAgentRunStore:
    return RuntimeAgentRunStore(
        StagingAgentRunStore(),
        conversation_archive=InMemoryStepArchive(PersistenceDomain.CONVERSATION),
        execution_archive=None,
    )


@pytest.mark.asyncio
async def test_step_preflight_rejects_flights_tasks_and_terminal_seals() -> None:
    store = _run_store_for_preflight()
    store._durability_flights["run"] = object()
    with pytest.raises(AIError) as flight_error:
        await store.preflight_close()
    assert flight_error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert not store._preflight

    store._durability_flights.clear()
    store._terminal_seals["run"] = object()
    with pytest.raises(AIError) as seal_error:
        await store.preflight_close()
    assert seal_error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    store._terminal_seals.clear()

    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    store._background_tasks.add(task)
    with pytest.raises(AIError) as task_error:
        await store.preflight_close()
    assert task_error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert not store._preflight
    assert task_error.value.safe_details["pending_tasks"] == 1
    release.set()
    await task
    await store.preflight_close()
    assert store._preflight


@pytest.mark.asyncio
async def test_runtime_object_preflight_rejects_pending_filesystem_work(
    tmp_path,
) -> None:
    store = FilesystemObjectStore(tmp_path / "objects")
    router = _RuntimeObjectRouter(
        {PersistenceDomain.EXECUTION: store},
        close_guard_stores=(store,),
    )
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    store._background_tasks.add(task)
    with pytest.raises(AIError) as error:
        await router.preflight_close()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    release.set()
    await task
    await router.preflight_close()


@pytest.mark.asyncio
async def test_runtime_object_preflight_ignores_external_filesystem_work(
    tmp_path,
) -> None:
    store = FilesystemObjectStore(tmp_path / "objects")
    router = _RuntimeObjectRouter(
        {PersistenceDomain.EXECUTION: store},
        close_guard_stores=(),
    )
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    store._background_tasks.add(task)
    try:
        await router.preflight_close()
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_execution_retention_releases_objects_after_execution_lookup() -> None:
    calls: list[str] = []

    async def close_retention(execution_id: str, *, tenant_id: str) -> bool:
        calls.append(f"retention:{execution_id}:{tenant_id}")
        return True

    async def execution_get(execution_id: str, *, tenant_id: str) -> object:
        calls.append(f"execution:{execution_id}:{tenant_id}")
        return SimpleNamespace(session_id=None, agent_run_seq=0, retention_closed=True,
                               status=ExecutionStatus.SUCCEEDED)

    async def release_object_scope(domain, *, owner_scope: str) -> None:
        calls.append(f"objects:{owner_scope}")

    async def read_source(callback):
        return await callback(None)

    async def execution_get_in_transaction(transaction, execution_id, *, tenant_id):
        return await execution_get(execution_id, tenant_id=tenant_id)


    controller = RuntimeRetentionController(
        execution=SimpleNamespace(executions=SimpleNamespace(
            close_retention=close_retention,
            get=execution_get,
            get_in_transaction=execution_get_in_transaction,
            state_store=SimpleNamespace(read=read_source),
        )),
        conversation=SimpleNamespace(sessions=None),
        namespace="runtime",
        objects=SimpleNamespace(release_object_scope=release_object_scope),
        plan=PersistencePlan(trace=StorageRoute.transient()),
    )

    await controller.release_execution_handoff("execution", tenant_id="tenant")

    assert calls == [
        "execution:execution:tenant",
        "retention:execution:tenant",
        "execution:execution:tenant",
        "objects:execution:execution",
    ]


@pytest.mark.asyncio
async def test_runtime_object_preflight_rejects_pending_sql_work(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'objects.db'}")
    store = SqlObjectStore(engine)
    router = _RuntimeObjectRouter(
        {PersistenceDomain.EXECUTION: store},
        close_guard_stores=(store,),
    )
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    store._background_tasks.add(task)
    try:
        with pytest.raises(AIError) as error:
            await router.preflight_close()
        assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
        release.set()
        await task
        await router.preflight_close()
    finally:
        await store._context.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_runtime_close_coordinator_does_not_close_lower_resources_after_preflight() -> (
    None
):
    calls: list[str] = []
    blocked = True

    async def preflight() -> None:
        calls.append("preflight")
        if blocked:
            raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)

    async def lower() -> None:
        calls.append("lower")

    coordinator = _RuntimeCloseCoordinator((preflight, lower))
    with pytest.raises(AIError) as error:
        await coordinator.close()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert calls == ["preflight"]

    blocked = False
    await coordinator.close()
    assert calls == ["preflight", "preflight", "lower"]


@pytest.mark.asyncio
async def test_local_execution_close_rejects_pending_command_owned_work() -> None:
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend._execution_buffer = None
    backend._run_store = None
    backend._live_broker = LiveExecutionEventBroker()
    backend._pending_turns = _PendingExecutionTurns()
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=backend._pending_turns, buffer=None, broker=backend._live_broker,
        events=None, tenant_id="tenant",
    )
    backend.turn_lifecycle.monitors = {}
    backend.turn_lifecycle.owners = {}
    backend._accepting = True
    backend._tasks = {}
    backend._executor = SimpleNamespace(pending_background_tasks=())
    backend._subagent_dispatcher = None
    backend._captured_usage = {}
    backend._terminal_events = {}
    backend._worker_failures = {}
    backend.publication.pending_events = {}
    backend.publication.pending_locks = {}
    backend._approval_pause_segments = {}
    backend._agent_run_only_worker_exits = set()
    backend._repository_instruction_provenance = {}
    backend._worker_cancel_requests = set()
    backend._worker_shutdown_requests = set()
    backend._recovery_reconcile_tasks = {}
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    backend._checkpoint_tasks = {task}
    backend._execution_durable_tasks = {"execution": {task}}

    with pytest.raises(AIError) as error:
        await backend.close()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert error.value.safe_details["pending_checkpoint_tasks"] == 1
    assert error.value.safe_details["pending_execution_tasks"] == 1
    assert error.value.safe_details["pending_background_tasks"] == 1

    release.set()
    await task
    await asyncio.sleep(0)
    await backend.close()
    assert backend._execution_durable_tasks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("buffered", (False, True))
async def test_runtime_release_waits_for_execution_scoped_durable_task(buffered: bool) -> None:
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend._execution_buffer = _ExecutionPayloadBuffer(InMemoryCacheBackend(max_bytes=1024)) if buffered else None
    if backend._execution_buffer is not None:
        backend._execution_buffer.bind_producer("execution", 2)
        await backend._execution_buffer.release("execution")
    backend._tenant_id = "tenant"
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=None, buffer=backend._execution_buffer, broker=None, events=None, tenant_id="tenant",
    )
    backend._tasks = {}
    backend._terminal_events = {}
    backend._worker_failures = {}
    backend._captured_usage = {}
    backend.publication.pending_events = {}
    backend.publication.pending_locks = {}
    backend._approval_pause_segments = {}
    backend._agent_run_only_worker_exits = set()
    backend._repository_instruction_provenance = {}
    backend._worker_cancel_requests = set()
    backend._worker_shutdown_requests = set()
    backend._recovery_reconcile_tasks = {}
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    backend._execution_durable_tasks = {"execution": {task}}

    with pytest.raises(AIError) as error:
        await backend.release_runtime_execution("execution", tenant_id="tenant")
    assert error.value.code is ErrorCode.STORAGE_CONFLICT

    if backend._execution_buffer is not None:
        assert backend._execution_buffer.has_scope("execution")

    release.set()
    await task
    await backend.release_runtime_execution("execution", tenant_id="tenant")
    assert backend._execution_durable_tasks == {}
    if backend._execution_buffer is not None:
        assert not backend._execution_buffer.has_scope("execution")


@pytest.mark.asyncio
@pytest.mark.parametrize("after_wait", ("fresh", "denied"))
async def test_execution_wait_rechecks_after_local_worker_quiescence(after_wait: str) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class Waiter:
        owned = True

        def owns_execution(self, execution_id: str, *, tenant_id: str) -> bool:
            del execution_id, tenant_id
            return self.owned

        async def wait_terminal(self, execution_id: str, *, tenant_id: str) -> None:
            del execution_id, tenant_id
            started.set()
            await release.wait()
            self.owned = False

        def worker_failure(
            self,
            execution_id: str,
            *,
            tenant_id: str,
        ) -> AIError | None:
            del execution_id, tenant_id
            return None

    class Authorization(TenantAuthorizationPolicy):
        denied = False

        async def authorize(
            self, principal: Principal, action: AuthorizationAction, resource: ResourceRef,
        ) -> None:
            if self.denied:
                raise AIError(ErrorCode.AUTHORIZATION_DENIED)
            await super().authorize(principal, action, resource)

    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="result-read", tenant_id="tenant")
    record = await _seed_result(state)
    authorization = Authorization()
    service = _result_service(state, authorization=authorization)
    bridge = _ExecutionRuntimeBridge()
    bridge.attach_runtime(Waiter())  # type: ignore[arg-type]
    service._runtime_bridge = bridge

    class LiveBroker:
        def __init__(self) -> None:
            self.abandoned: list[str] = []

        def abandon_prepared_local_producer(self, execution_id: str) -> None:
            self.abandoned.append(execution_id)

    live_broker = LiveBroker()
    service._live_broker = live_broker
    task = asyncio.create_task(
        service.wait(
            "execution",
            principal=Principal("principal", "tenant", "service"),
            timeout_seconds=1,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert live_broker.abandoned == ["execution"]
        assert not task.done()
        if after_wait == "denied":
            authorization.denied = True
        else:
            await state.execution.executions.compare_and_swap(
                "execution", tenant_id="tenant", expected_revision=record.revision,
                next_record=replace(
                    record, revision=record.revision + 1,
                    result=replace(record.result, output=StoredPayload.inline_json({"fresh": True})),
                ),
            )
        release.set()
        if after_wait == "denied":
            with pytest.raises(AIError) as error:
                await task
            assert error.value.code is ErrorCode.AUTHORIZATION_DENIED
        else:
            assert (await task).output == {"fresh": True}
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await state.close()


def _running_task_graph_state() -> TaskGraphState:
    node = TaskNode("node")
    state = TaskNodeView(
        "graph",
        "node",
        (),
        TaskStatus.RUNNING,
        "worker",
        1,
        None,
        None,
        None,
        None,
    )
    return TaskGraphState(
        "graph",
        TaskStatus.RUNNING,
        (node,),
        (state,),
    )


def _terminal_task_graph_state() -> TaskGraphState:
    return TaskGraphState("graph", TaskStatus.SUCCEEDED, (), ())


def _running_task_event() -> TaskEvent:
    return TaskEvent(
        1,
        "graph",
        2,
        TaskEventType.NODE_CHANGED,
        datetime.now(timezone.utc),
        TaskStatus.RUNNING,
        TaskStatus.READY,
        "node",
        "worker",
        1,
    )


def _terminal_task_event(sequence: int = 1) -> TaskEvent:
    return TaskEvent(
        1,
        "graph",
        sequence,
        TaskEventType.GRAPH_ADMITTED if sequence == 1 else TaskEventType.GRAPH_CHANGED,
        datetime.now(timezone.utc),
        TaskStatus.SUCCEEDED,
        None if sequence == 1 else TaskStatus.RUNNING,
    )


class _RunningTaskRepository:
    async def get_header(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> ResourceRef:
        return ResourceRef(ResourceKind.TASK_GRAPH, graph_id, tenant_id)

    async def get_graph(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> object:
        del graph_id, tenant_id
        return SimpleNamespace(status=TaskStatus.RUNNING)

    async def graph_state(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskGraphState:
        del graph_id, tenant_id
        return _running_task_graph_state()

    async def latest_event(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskEvent:
        del graph_id, tenant_id
        return _running_task_event()

    async def list_events(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        limit: int,
    ) -> Page[TaskEvent]:
        del graph_id, tenant_id, after_event_seq, limit
        return Page(())


class _AllowAuthorization:
    async def authorize(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


class _LostTaskWaiter:
    def owns_graph(self, graph_id: str, *, tenant_id: str) -> bool:
        del graph_id, tenant_id
        return False

    def graph_activity_generation(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> "int | None":
        del graph_id, tenant_id
        return None

    def graph_failure(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> "AIError | None":
        del graph_id, tenant_id
        return None

    async def wait_graph_activity(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_generation: "int | None" = None,
    ) -> None:
        del graph_id, tenant_id, after_generation
        raise AssertionError("lost owner must not wait for local activity")


class _TerminalTaskRepository:
    async def get_header(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> ResourceRef:
        return ResourceRef(ResourceKind.TASK_GRAPH, graph_id, tenant_id)

    async def get_graph(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> object:
        return SimpleNamespace(
            graph_id=graph_id,
            tenant_id=tenant_id,
            status=TaskStatus.SUCCEEDED,
        )

    async def graph_state(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskGraphState:
        del graph_id, tenant_id
        return _terminal_task_graph_state()

    async def latest_event(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskEvent:
        del graph_id, tenant_id
        return _terminal_task_event()


class _TransitionTaskRepository(_TerminalTaskRepository):
    def __init__(self) -> None:
        self.graph_state_reads = 0
        self.event_reads = 0

    async def latest_event(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskEvent:
        del graph_id, tenant_id
        return _running_task_event()

    async def list_events(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        limit: int,
    ) -> Page[TaskEvent]:
        del graph_id, tenant_id, limit
        self.event_reads += 1
        if self.event_reads == 1:
            return Page(())
        return Page((_terminal_task_event(after_event_seq + 1),))

    async def graph_state(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskGraphState:
        del graph_id, tenant_id
        self.graph_state_reads += 1
        return _terminal_task_graph_state()


class _TerminalTaskWaiter:
    def __init__(self, error: "AIError | None" = None) -> None:
        self.error = error
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.owned = True

    def owns_graph(self, graph_id: str, *, tenant_id: str) -> bool:
        del graph_id, tenant_id
        return self.owned

    def graph_activity_generation(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> int:
        del graph_id, tenant_id
        return 0

    def graph_failure(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> "AIError | None":
        del graph_id, tenant_id
        return None

    async def wait_graph_activity(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_generation: "int | None" = None,
    ) -> None:
        del graph_id, tenant_id, after_generation
        self.started.set()
        if self.error is not None:
            raise self.error
        await self.release.wait()
        self.owned = False


def _terminal_task_service(
    waiter: _TerminalTaskWaiter,
    *,
    tasks: "object | None" = None,
) -> DefaultTaskGraphService:
    return DefaultTaskGraphService(
        SimpleNamespace(tasks=_TerminalTaskRepository() if tasks is None else tasks),
        _AllowAuthorization(),
        local_waiter=waiter,
    )


@pytest.mark.asyncio
async def test_task_wait_returns_current_terminal_graph_state_without_local_wait() -> None:
    waiter = _TerminalTaskWaiter()
    service = _terminal_task_service(waiter)

    result = await service.wait(
        "graph",
        principal=Principal("principal", "tenant", "service"),
        timeout_seconds=1,
    )

    assert result.status is TaskStatus.SUCCEEDED
    assert not waiter.started.is_set()


@pytest.mark.asyncio
async def test_task_wait_prefers_persisted_terminal_state_without_local_wait() -> None:
    waiter = _TerminalTaskWaiter(AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED))
    repository = _TransitionTaskRepository()
    service = _terminal_task_service(waiter, tasks=repository)

    result = await service.wait(
        "graph",
        principal=Principal("principal", "tenant", "service"),
        timeout_seconds=1,
    )

    assert not waiter.started.is_set()
    assert repository.graph_state_reads == 1
    assert repository.event_reads == 0
    assert result.status is TaskStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_task_wait_uses_durable_recheck_after_local_owner_is_lost() -> None:
    persistence = SimpleNamespace(tasks=_RunningTaskRepository())
    service = DefaultTaskGraphService(
        persistence,
        _AllowAuthorization(),
        local_waiter=_LostTaskWaiter(),
    )

    with pytest.raises(AIError) as error:
        await service.wait(
            "graph",
            principal=Principal("principal", "tenant", "service"),
            timeout_seconds=0.05,
        )

    assert error.value.code is ErrorCode.TASK_WAIT_TIMEOUT


@pytest.mark.asyncio
async def test_task_service_preflight_blocks_pending_detached_finalizer() -> None:
    service = DefaultTaskGraphService(SimpleNamespace(), _AllowAuthorization())
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    service._detached_finalizers.add(task)
    with pytest.raises(AIError) as error:
        await service.preflight_close()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    release.set()
    await task
    await asyncio.sleep(0)
    await service.preflight_close()


@pytest.mark.asyncio
async def test_standalone_task_graph_service_preflights_before_launcher_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Launcher:
        shutdown_called = False

        def __init__(self, tasks: object, runner: object, *, owner: str) -> None:
            del tasks, runner, owner

        async def shutdown(self) -> None:
            self.shutdown_called = True

    class Service:
        def __init__(
            self, persistence: object, authorization: object, launcher: object
        ) -> None:
            del persistence, authorization
            self.launcher = launcher

        async def drain_owned_finalizers(self) -> None:
            return None

        async def preflight_close(self) -> None:
            raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)

    import linktools.ai.task._api as api_module

    monkeypatch.setattr(api_module, "LocalTaskGraphLauncher", Launcher)
    monkeypatch.setattr(api_module, "DefaultTaskGraphService", Service)
    with pytest.raises(AIError) as error:
        async with open_local_task_graph_service(
            SimpleNamespace(tasks=object()),
            _AllowAuthorization(),
            runner=object(),
            owner="owner",
        ):
            raise AssertionError("context must fail during preflight")
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
