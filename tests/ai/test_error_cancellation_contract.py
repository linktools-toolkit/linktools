#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cancellation and capability error-boundary behavior."""

from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
from linktools.ai.persistence import Persistence
import asyncio
import gc
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import get_args, get_origin, get_type_hints
from unittest.mock import AsyncMock
from weakref import ref

import pytest
import pytest_asyncio
from linktools.ai.asset._sql import SqlAssetBackend
from linktools.ai.capability import SubagentDelegate
from linktools.ai.core import ExecutionStatus, Principal
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime._execution import DefaultExecutionService
from linktools.ai.runtime._agent_executor import (
    _cleanup_agent_run_resources,
)
from linktools.ai.core import HandoffGate
from linktools.ai.runtime._current_toolsets import _MCPToolsetScope
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.execution.events import LiveExecutionEventBroker
from linktools.ai.runtime._pending_turn import _PendingExecutionTurns
from linktools.ai.runtime._mcp import (
    _MCPBinding,
    _MCPCapability,
    _raise_primary_after_cleanup,
    close_mcp_resources,
    materialize_mcp_capabilities,
    prepare_mcp_projections,
)
from linktools.ai.runtime._subagent import SubagentDispatcher
from linktools.ai.spec import MCPServerSpec, mcp_server_selector
from linktools.ai.task import (
    DefaultTaskGraphService,
    TaskGraphLaunch,
    TaskGraphLimits,
    TaskLease,
)
from linktools.ai.task._local import LocalTaskGraphLauncher, _LeaseState
from linktools.ai.core import Principal, PrincipalKind
from linktools.ai.workspace import LocalWorkspaceBackend


@pytest_asyncio.fixture
async def execution_storage() -> AsyncIterator[Persistence]:
    storage = PersistenceStorage.in_memory()
    storage = Persistence(storage)
    await storage.initialize(namespace="boundary", tenant_id="tenant")
    try:
        yield storage
    finally:
        await storage.close()


def test_subagent_delegate_contract_requires_mapping_result() -> None:
    return_type = get_type_hints(SubagentDelegate.__call__)["return"]
    args = get_args(return_type)
    assert get_origin(return_type) is dict
    assert len(args) == 2
    assert args[0] is str


@pytest.mark.asyncio
async def test_mcp_materialization_rejects_unselected_server(tmp_path) -> None:
    with pytest.raises(AIError) as error:
        await materialize_mcp_capabilities(
            (MCPServerSpec("server", "echo"),),
            (),
            workspace_backend=None,
            host_cwd=str(tmp_path),
            bindings={},
            projections={},
            tool_operations=None,
            tool_metrics=None,
        )

    assert error.value.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID


@pytest.mark.asyncio
async def test_mcp_materialization_rejects_disabled_workspace() -> None:
    server = MCPServerSpec("server", "echo")
    binding = _MCPBinding(
        None,
        None,
        {"version": 1, "boundary": "host-stdio"},
    )
    projections = await prepare_mcp_projections(
        (server,),
        {server.id: binding},
        asset_readers={},
        sandboxed=False,
    )

    with pytest.raises(AIError) as error:
        await materialize_mcp_capabilities(
            (server,),
            (mcp_server_selector(server.id),),
            workspace_backend=None,
            host_cwd=None,
            bindings={server.id: binding},
            projections=projections,
            tool_operations=None,
            tool_metrics=None,
        )

    assert error.value.code is ErrorCode.SANDBOX_UNAVAILABLE


@pytest.mark.asyncio
async def test_mcp_requires_stdio_support_on_the_selected_workspace(tmp_path) -> None:
    sandbox = LocalWorkspaceBackend(tmp_path)
    server = MCPServerSpec("server", "echo")
    binding = _MCPBinding(
        None,
        None,
        sandbox.stdio_execution_policy(),
    )
    projections = await prepare_mcp_projections(
        (server,),
        {server.id: binding},
        asset_readers={},
        sandboxed=True,
    )

    with pytest.raises(AIError) as error:
        await materialize_mcp_capabilities(
            (server,),
            (mcp_server_selector(server.id),),
            workspace_backend=object(),
            host_cwd=None,
            bindings={server.id: binding},
            projections=projections,
            tool_operations=None,
            tool_metrics=None,
        )

    assert error.value.code is ErrorCode.SANDBOX_UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ("streamable-http", "sse"))
async def test_remote_mcp_materialization_does_not_require_sandbox_or_cwd(
    transport: str,
) -> None:
    server = MCPServerSpec(
        "remote",
        transport=transport,
        url="https://example.test/mcp",
        headers={"X-Test": "value"},
    )
    binding = _MCPBinding(
        None,
        None,
        {"version": 1, "boundary": "host-network"},
    )
    projections = await prepare_mcp_projections(
        (server,),
        {server.id: binding},
        asset_readers={},
        sandboxed=False,
    )
    capabilities = await materialize_mcp_capabilities(
        (server,),
        (mcp_server_selector(server.id),),
        workspace_backend=None,
        host_cwd=None,
        bindings={server.id: binding},
        projections=projections,
        tool_operations=None,
        tool_metrics=None,
    )
    try:
        assert len(capabilities) == 1
        assert isinstance(capabilities[0], _MCPCapability)
    finally:
        await close_mcp_resources(capabilities)


@pytest.mark.asyncio
async def test_mcp_cleanup_failure_keeps_the_execution_error() -> None:
    class FailedClient:
        async def close_resources(self) -> None:
            raise RuntimeError("process cleanup failed")

    capability = _MCPCapability("mcp", object(), FailedClient())
    execution_error = ValueError("execution failed")

    scope = _MCPToolsetScope(SimpleNamespace(release_resources=lambda scope: None), None, None, None)
    scope._mcp = (capability,)
    with pytest.raises(ValueError) as error:
        await scope.__aexit__(type(execution_error), execution_error, None)

    assert error.value is execution_error
    assert isinstance(error.value.__cause__, AIError)
    assert error.value.__cause__.code is ErrorCode.MCP_CLEANUP_FAILED


@pytest.mark.asyncio
async def test_mcp_cleanup_failure_is_typed_without_an_execution_error() -> None:
    class FailedClient:
        async def close_resources(self) -> None:
            raise RuntimeError("process cleanup failed")

    capability = _MCPCapability("mcp", object(), FailedClient())

    with pytest.raises(AIError) as error:
        await close_mcp_resources((capability,))

    assert error.value.code is ErrorCode.MCP_CLEANUP_FAILED


@pytest.mark.asyncio
async def test_agent_run_cleanup_keeps_execution_error() -> None:
    execution_error = ValueError("execution failed")

    class FailedSession:
        async def close(self) -> None:
            raise RuntimeError("session close failed")

    with pytest.raises(ValueError) as error:
        await _cleanup_agent_run_resources(FailedSession(), execution_error)

    assert error.value is execution_error
    assert isinstance(error.value.__cause__, AIError)
    assert error.value.__cause__.code is ErrorCode.SANDBOX_CLEANUP_FAILED


def test_mcp_initialization_cleanup_failure_keeps_the_primary_error() -> None:
    primary_error = ValueError("initialization failed")

    with pytest.raises(ValueError) as error:
        _raise_primary_after_cleanup(
            primary_error,
            RuntimeError("cleanup failed"),
        )

    assert error.value is primary_error
    assert isinstance(error.value.__cause__, AIError)
    assert error.value.__cause__.code is ErrorCode.MCP_CLEANUP_FAILED


@pytest.mark.asyncio
async def test_asset_sql_apply_preserves_cancellation(monkeypatch) -> None:
    async def cancelled(
        self,
        changes,
        expected_revision,
        idempotency_key,
        request_digest,
    ):
        del self, changes, expected_revision, idempotency_key, request_digest
        raise asyncio.CancelledError

    monkeypatch.setattr(SqlAssetBackend, "_apply_once_transaction", cancelled)
    backend = object.__new__(SqlAssetBackend)

    with pytest.raises(asyncio.CancelledError):
        await backend._apply_once((), None, None, None)


@pytest.mark.asyncio
async def test_handoff_gate_recovers_after_cancelled_cleanup() -> None:
    gate = HandoffGate[tuple[str, str], None]()
    key = ("tenant", "execution")

    state, owner = await gate.request_release(key)
    assert owner is True
    await gate.finish_release(key, state, succeeded=False)

    await asyncio.wait_for(gate.acquire_hold(key, "task:graph:node"), 1)
    state, owner = await gate.release_hold(key, "task:graph:node")
    assert state is not None
    assert owner is True
    await gate.finish_release(key, state, succeeded=True)


@pytest.mark.asyncio
async def test_immediate_terminal_execution_waits_for_task_dependency_hold(execution_storage: Persistence) -> None:
    from linktools.ai.runtime._execution import _ExecutionRuntimeBridge

    service = object.__new__(DefaultExecutionService)
    service._runtime_bridge = _ExecutionRuntimeBridge()
    service._handoff = HandoffGate()

    from dataclasses import replace
    from linktools.ai.core import StopReason, UsageMetrics
    from linktools.ai.persistence.contracts import ResultRecord
    from linktools.ai.storage import StoredPayload
    from .test_step_projection import _execution

    record = _execution()
    await execution_storage.execution.executions.create_execution(replace(
        record, status=ExecutionStatus.SUCCEEDED, completed_at=record.updated_at,
        result=ResultRecord(StoredPayload.inline_json("answer"), StopReason.END_TURN, UsageMetrics(), record.updated_at),
    ))
    service._repositories = execution_storage.execution
    service._port = SimpleNamespace(read_source_execution=service._repositories.executions.get)
    release_started = asyncio.Event()
    release_finished = asyncio.Event()

    async def release_terminal(execution_id: str, *, tenant_id: str, terminal_commit: bool = False) -> bool:
        assert terminal_commit is True
        current = await execution_storage.execution.executions.get(execution_id, tenant_id=tenant_id)
        assert current is not None and not current.dependency_hold_ids
        release_started.set()
        await release_finished.wait()
        return True

    service._release_terminal = release_terminal
    await service.acquire_dependency_hold(
        "execution",
        tenant_id="tenant",
        hold_id="task:graph:node",
    )
    cleanup = asyncio.create_task(
        service.request_terminal_handoff("execution", tenant_id="tenant")
    )
    await asyncio.sleep(0)
    assert not release_started.is_set()

    release_hold = asyncio.create_task(
        service.release_dependency_hold(
            "execution",
            tenant_id="tenant",
            hold_id="task:graph:node",
        )
    )
    try:
        await asyncio.wait_for(release_started.wait(), 5)
    finally:
        release_finished.set()
        await asyncio.wait_for(asyncio.gather(cleanup, release_hold), 5)


@pytest.mark.asyncio
async def test_task_scheduler_arm_cancellation_detaches_pending_launcher() -> None:
    class Launcher:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def start(self, launch: object) -> object:
            del launch
            self.started.set()
            await self.release.wait()
            return object()

    launcher = Launcher()
    service = DefaultTaskGraphService(SimpleNamespace(), SimpleNamespace(), launcher)
    launch = TaskGraphLaunch(
        "graph",
        Principal("workspace", "tenant", PrincipalKind.LOCAL_TRUSTED.value),
        TaskGraphLimits(),
    )
    task = asyncio.create_task(service._arm_graph(launch))
    await launcher.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    pending = tuple(service._detached_finalizers)
    assert pending
    launcher.release.set()
    await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)
    assert service._detached_finalizers == set()


@pytest.mark.asyncio
async def test_task_shutdown_waits_for_cancellation_resistant_graph_cleanup() -> None:
    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._hold_cleanup_failure = None
    launcher._accepting = True
    launcher._lock = asyncio.Lock()
    launcher._runner = SimpleNamespace()
    cancelled = asyncio.Event()
    release = asyncio.Event()

    async def graph_cleanup() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
            raise

    task = asyncio.create_task(graph_cleanup())
    await asyncio.sleep(0)
    launcher._graphs = {("tenant", "graph"): SimpleNamespace(task=task, closed=False)}

    shutdown = asyncio.create_task(launcher.shutdown())
    await asyncio.wait_for(cancelled.wait(), 1)
    assert not shutdown.done()

    release.set()
    await asyncio.wait_for(shutdown, 1)
    assert launcher._graphs == {}


@pytest.mark.asyncio
async def test_task_shutdown_drains_runner_owned_background_work() -> None:
    release = asyncio.Event()

    async def cleanup() -> None:
        await release.wait()

    cleanup_task = asyncio.create_task(cleanup())

    class Runner:
        @property
        def pending_background_tasks(self):
            return () if cleanup_task.done() else (cleanup_task,)

        @property
        def pending_cancelled_tasks(self):
            return ()

        @property
        def background_failure(self):
            return None

    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._hold_cleanup_failure = None
    launcher._accepting = True
    launcher._graphs = {}
    launcher._lock = asyncio.Lock()
    launcher._runner = Runner()

    shutdown = asyncio.create_task(launcher.shutdown())
    await asyncio.sleep(0)
    assert not shutdown.done()

    release.set()
    await asyncio.wait_for(shutdown, 1)
    assert cleanup_task.done()


@pytest.mark.asyncio
async def test_task_shutdown_surfaces_runner_background_failure() -> None:
    failure = AIError(
        ErrorCode.STORAGE_RECOVERY_REQUIRED,
        safe_details={"phase": "task_graph_shutdown_test"},
    )

    class Runner:
        @property
        def pending_background_tasks(self):
            return ()

        @property
        def pending_cancelled_tasks(self):
            return ()

        @property
        def background_failure(self):
            return failure

    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._accepting = True
    launcher._graphs = {}
    launcher._lock = asyncio.Lock()
    launcher._runner = Runner()

    with pytest.raises(AIError) as error:
        await launcher.shutdown()
    assert error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert error.value.safe_details["phase"] == "task_graph_shutdown_test"


@pytest.mark.asyncio
async def test_task_heartbeat_loss_waits_for_cancellation_resistant_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Runner:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled = asyncio.Event()
            self.release = asyncio.Event()

        async def run(self, *args, **kwargs):
            del args, kwargs
            self.started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                await self.release.wait()
                raise

        async def cancel(self, *args, **kwargs):
            del args, kwargs
            raise AssertionError("lease-loss cleanup must cancel the owned runner task")

    runner = Runner()

    async def lost_heartbeat(self, lease_state, *, tenant_id, stop):
        del self, lease_state, tenant_id, stop
        await runner.started.wait()
        raise AIError(ErrorCode.TASK_FENCE_STALE)

    monkeypatch.setattr(LocalTaskGraphLauncher, "_heartbeat", lost_heartbeat)
    launcher = object.__new__(LocalTaskGraphLauncher)
    launcher._repository = SimpleNamespace()
    launcher._runner = runner
    run = SimpleNamespace(
        request=TaskGraphLaunch(
            "graph",
            Principal("workspace", "tenant", PrincipalKind.LOCAL_TRUSTED.value),
            TaskGraphLimits(),
            correlation={},
        ),
        condition=asyncio.Condition(),
        generation=0,
        failure=None,
        closed=False,
    )
    node = SimpleNamespace(node_id="node", dependencies=(), task=None)
    lease_state = _LeaseState(TaskLease(
        graph_id="graph",
        node_id="node",
        tenant_id="tenant",
        owner="test-owner",
        fence=1,
        lease_expires_at=datetime.now(timezone.utc) + timedelta(minutes=1),
        execution_id="execution",
    ))

    task = asyncio.create_task(launcher._run_node(run, node, lease_state))
    await asyncio.wait_for(runner.started.wait(), 1)
    await asyncio.wait_for(runner.cancelled.wait(), 1)
    assert not task.done()

    runner.release.set()
    await asyncio.wait_for(task, 1)
    assert runner.cancelled.is_set()


@pytest.mark.asyncio
async def test_subagent_cleanup_failure_does_not_retain_cancel_frame() -> None:
    class Payload:
        pass

    payloads = []

    class Execution:
        async def inspect(self, execution_id, *, principal):
            return SimpleNamespace(status=ExecutionStatus.STARTED)

        async def cancel(self, execution_id, request):
            payload = Payload()
            payloads.append(ref(payload))
            raise RuntimeError("cleanup failed")

    dispatcher = SubagentDispatcher(None, None, Execution())

    async def cancel() -> None:
        with pytest.raises(AIError) as failure:
            await dispatcher.cancel_child(
                "child", parent_execution_id="parent",
                principal=Principal("workspace", "tenant", PrincipalKind.LOCAL_TRUSTED.value),
            )
        assert isinstance(failure.value.__cause__.__cause__, RuntimeError)
        assert failure.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED

    await asyncio.create_task(cancel())
    await asyncio.sleep(0)
    gc.collect()

    failure = dispatcher.background_failure
    assert failure is not None
    assert failure.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert failure.safe_details["execution_id"] == "child"
    assert len(payloads) == 1
    assert payloads[0]() is None


@pytest.mark.asyncio
async def test_subagent_child_cleanup_failure_does_not_replace_cancellation() -> None:
    class Execution:
        def __init__(self) -> None:
            self.cancel_started = asyncio.Event()
            self.finish_cancel = asyncio.Event()
            self.status = ExecutionStatus.STARTED

        async def inspect(self, *args, **kwargs):
            del args, kwargs
            return SimpleNamespace(status=self.status)

        async def cancel(self, *args, **kwargs):
            del args, kwargs
            self.cancel_started.set()
            await self.finish_cancel.wait()
            raise RuntimeError("cleanup failed")

    execution = Execution()
    dispatcher = object.__new__(SubagentDispatcher)
    dispatcher._execution = execution
    dispatcher._detached_tasks = set()
    dispatcher._background_failures = {}
    task = asyncio.create_task(
        dispatcher.cancel_child(
            "execution",
            parent_execution_id="parent",
            principal=Principal("workspace", "tenant", PrincipalKind.LOCAL_TRUSTED.value),
        )
    )
    await execution.cancel_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    pending = dispatcher.pending_background_tasks
    assert pending
    execution.finish_cancel.set()
    await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)
    assert dispatcher.pending_background_tasks == ()
    failure = dispatcher.background_failure
    assert failure is not None
    assert failure.code is ErrorCode.STORAGE_RECOVERY_REQUIRED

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
    backend._subagent_dispatcher = dispatcher
    backend._checkpoint_tasks = set()
    backend._execution_durable_tasks = {}
    backend._captured_usage = {}
    backend._terminal_events = {}
    backend._worker_failures = {}
    backend._worker_cancel_requests = set()
    backend._worker_shutdown_requests = set()
    backend._recovery_reconcile_tasks = {}
    backend.publication.pending_events = {}
    backend.publication.pending_locks = {}
    backend._approval_pause_segments = {}
    backend._agent_run_only_worker_exits = set()
    backend._repository_instruction_provenance = {}
    with pytest.raises(AIError) as close_error:
        await backend.close()
    assert close_error.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert close_error.value.safe_details["background_failures"] == 1

    execution.status = ExecutionStatus.CANCELLED
    await dispatcher.cancel_child(
        "execution",
        parent_execution_id="parent",
        principal=Principal("workspace", "tenant", PrincipalKind.LOCAL_TRUSTED.value),
    )
    assert dispatcher.background_failure is None
    await backend.close()
