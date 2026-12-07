#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Execution service start-claim race coverage."""

import asyncio
from dataclasses import replace

import pytest
from linktools.ai.persistence import Persistence
from linktools.ai.agent import AgentBinding, AgentCompiler
from linktools.ai.core import (
    ExecutionStatus,
    Page,
    Principal,
    TenantAuthorizationPolicy,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.model import create_model_binding
from linktools.ai.execution import ExecutionRequest
from linktools.ai.persistence import PersistenceDomain, PersistenceStorage
from linktools.ai.execution.events import LiveExecutionEventBroker
from linktools.ai.runtime._execution import (
    CancelEffectOutcome,
    DefaultExecutionService,
    _ExecutionRuntimeBridge,
)
from linktools.ai.persistence.contracts import ExecutionRecord
from linktools.ai.spec import AgentSpec
from sqlalchemy.ext.asyncio import create_async_engine


def _binding() -> AgentBinding:
    spec = AgentSpec("agent", model="model")
    models = {"model": create_model_binding(api="openai", model="gpt-test")}
    compiler = AgentCompiler(
        models=models, candidates=(), agents={spec.id: spec},
    )
    return compiler.bind(compiler.compile(spec))


class _BindingCatalog:
    def __init__(self, binding: AgentBinding | None = None) -> None:
        self._binding = binding

    def binding(self, digest: str) -> AgentBinding:
        binding = _binding() if self._binding is None else self._binding
        assert digest == binding.binding_digest
        return binding


class _History:
    async def history(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        cursor: str | None,
        limit: int,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        step_index: int | None = None,
        tool_call_id: str | None = None,
        message_seq: int | None = None,
        part_index: int | None = None,
    ) -> Page[object]:
        del execution_id, tenant_id, cursor, limit
        return Page((), None)

    async def trace(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        cursor: str | None,
        limit: int,
        agent_run_seq: int | None = None,
        model_request_seq: int | None = None,
        step_index: int | None = None,
        tool_call_id: str | None = None,
    ) -> Page[object]:
        del execution_id, tenant_id, cursor, limit
        return Page((), None)

    async def transcript(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        cursor: str | None,
        limit: int,
    ) -> Page[object]:
        del execution_id, tenant_id, cursor, limit
        return Page((), None)


class _Launcher:
    def __init__(self, repository: object | None = None) -> None:
        self.calls = 0
        self._started: set[str] = set()
        self._repository = repository

    async def prepare_start(
        self,
        request: ExecutionRequest,
        execution: ExecutionRecord,
        identity: object,
    ) -> ExecutionRecord:
        del request, identity
        started = replace(execution, status=ExecutionStatus.STARTED, revision=execution.revision + 1)
        repository = self._repository
        if repository is not None:
            await repository.compare_and_swap(
                execution.execution_id,
                tenant_id=repository.tenant_id,
                expected_revision=execution.revision,
                next_record=started,
            )
        return started

    async def launch(self, request: ExecutionRequest, execution: ExecutionRecord) -> None:
        del request
        if execution.execution_id in self._started:
            return
        self._started.add(execution.execution_id)
        self.calls += 1
        await asyncio.sleep(0.01)

    async def cancel(self, execution: object, *, force: bool = False) -> CancelEffectOutcome:
        del execution
        return CancelEffectOutcome.CONFIRMED

    def worker_failure(self, execution_id: str, *, tenant_id: str) -> AIError | None:
        del execution_id, tenant_id
        return None

    def worker_installed(self, execution_id: str) -> bool:
        del execution_id
        return False

    def owns_execution(self, execution_id: str, *, tenant_id: str) -> bool:
        del execution_id, tenant_id
        return False


def _request(
    prompt: str,
    principal: Principal,
    idempotency_key: str,
    *,
    memory_scope: str | None = None,
) -> ExecutionRequest:
    return ExecutionRequest(
        user_prompt=prompt,
        principal=principal,
        idempotency_key=idempotency_key,
        memory_scope=memory_scope,
        mode="run",
        planning=False,
        thinking=False,
    )


def _service(
    state: Persistence,
    *,
    backend: _Launcher | None = None,
    operation_ids: object | None = None,
    binding: AgentBinding | None = None,
) -> DefaultExecutionService:
    kwargs: dict[str, object] = {}
    if operation_ids is not None:
        kwargs["operation_ids"] = operation_ids
    runtime_bridge = _ExecutionRuntimeBridge()
    if backend is not None:
        runtime_bridge.attach_runtime(backend)
    return DefaultExecutionService(
        state.execution,
        state.object_store(PersistenceDomain.EXECUTION),
        TenantAuthorizationPolicy(),
        sessions=state.conversation.sessions,
        catalog=_BindingCatalog(binding),
        compiler=object(),
        runtime_bridge=runtime_bridge,
        live_broker=LiveExecutionEventBroker(),
        history_reader=_History(),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_execution_start_claim_has_one_launcher_winner() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="service-start", tenant_id="tenant")
    try:
        launcher = _Launcher(state.execution.executions)
        service = _service(
            state,
            backend=launcher,
            operation_ids=iter(("execution-a", "execution-b")).__next__,
        )
        request = _request(
            "hello",
            Principal("owner", "tenant"),
            "same",
            memory_scope="test",
        )
        binding_digest = _binding().binding_digest
        first, second = await asyncio.gather(
            service.start(binding_digest, request),
            service.start(binding_digest, request),
        )
        assert first.execution_id == second.execution_id
        assert launcher.calls == 1
        started = await state.execution.executions.get(first.execution_id, tenant_id="tenant")
        assert started is not None
        assert started.agent_run_seq == 0
        first_attempt = await state.execution.executions.claim_next_agent_run(
            first.execution_id,
            tenant_id="tenant",
            expected_revision=started.revision,
            expected_agent_run_seq=0,
        )
        assert first_attempt.agent_run_seq == 1
        second_attempt = await state.execution.executions.claim_next_agent_run(
            first.execution_id,
            tenant_id="tenant",
            expected_revision=first_attempt.revision,
            expected_agent_run_seq=1,
        )
        assert second_attempt.agent_run_seq == 2
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_task_start_holds_immediate_terminal_execution_before_return() -> None:
    from linktools.ai.core import StopReason, UsageMetrics
    from linktools.ai.persistence.contracts import ResultRecord
    from linktools.ai.storage import StoredPayload

    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="service-start-handoff", tenant_id="tenant")
    release_started = asyncio.Event()
    release_finished = asyncio.Event()

    class ImmediateTerminalLauncher(_Launcher):
        service: DefaultExecutionService

        async def launch(
            self,
            request: ExecutionRequest,
            execution: ExecutionRecord,
        ) -> None:
            await super().launch(request, execution)
            current = await self._repository.get(execution.execution_id, tenant_id=self._repository.tenant_id)
            await self._repository.compare_and_swap(
                current.execution_id, tenant_id=self._repository.tenant_id,
                expected_revision=current.revision,
                next_record=replace(current, status=ExecutionStatus.SUCCEEDED,
                    revision=current.revision + 1, completed_at=current.updated_at,
                    result=ResultRecord(StoredPayload.inline_json("answer"), StopReason.END_TURN,
                        UsageMetrics(), current.updated_at)),
            )
            await self.service.request_terminal_handoff(
                execution.execution_id,
                tenant_id=self._repository.tenant_id,
            )

    async def release_terminal(execution_id: str, *, tenant_id: str, terminal_commit: bool = False) -> bool:
        current = await state.execution.executions.get(execution_id, tenant_id=tenant_id)
        assert current is not None and current.status is ExecutionStatus.SUCCEEDED
        assert terminal_commit is current.conversation
        assert not current.dependency_hold_ids
        release_started.set()
        await release_finished.wait()
        return True

    try:
        launcher = ImmediateTerminalLauncher(state.execution.executions)
        service = _service(state, backend=launcher)
        service._release_terminal = release_terminal
        launcher.service = service
        hold_id = "task:immediate-terminal:node"
        handle = await service.start(
            _binding().binding_digest,
            _request("hello", Principal("owner", "tenant"), "handoff-key"),
            dependency_hold_id=hold_id,
        )
        await asyncio.sleep(0)
        assert not release_started.is_set()

        cleanup = asyncio.create_task(
            service.release_dependency_hold(
                handle.execution_id,
                tenant_id="tenant",
                hold_id=hold_id,
            )
        )
        try:
            await asyncio.wait_for(release_started.wait(), 5)
        finally:
            release_finished.set()
            await asyncio.wait_for(cleanup, 5)
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_sql_execution_start_keeps_attempt_sequence_zero(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'runtime.db'}")
    await provision_database(engine)
    state = Persistence(PersistenceStorage.sql(engine))
    await state.initialize(namespace="sql-start", tenant_id="tenant")
    try:
        service = _service(state, backend=_Launcher(state.execution.executions))
        handle = await service.start(
            _binding().binding_digest,
            _request("hello", Principal("owner", "tenant"), "sql-start-key"),
        )
        started = await state.execution.executions.get(handle.execution_id, tenant_id="tenant")
        assert started is not None
        assert started.agent_run_seq == 0
    finally:
        await state.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_local_sqlite_execution_start_keeps_attempt_sequence_zero(tmp_path) -> None:
    state = Persistence(PersistenceStorage.from_root(tmp_path / "runtime", exclusive_writer=True))
    await state.initialize(namespace="filesystem-start", tenant_id="tenant")
    try:
        service = _service(state, backend=_Launcher(state.execution.executions))
        handle = await service.start(
            _binding().binding_digest,
            _request(
                "hello",
                Principal("owner", "tenant"),
                "filesystem-start-key",
            ),
        )
        started = await state.execution.executions.get(
            handle.execution_id,
            tenant_id="tenant",
        )
        assert started is not None
        assert started.agent_run_seq == 0
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_unbound_runtime_bridge_rejects_runtime_access() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="terminal-verifier", tenant_id="tenant")
    try:
        service = _service(state)

        with pytest.raises(AIError) as error:
            service.runtime_backend()
        assert error.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
    finally:
        await state.close()
