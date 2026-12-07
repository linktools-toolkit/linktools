#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Subagent repository-instruction pin inheritance contracts."""

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from linktools.ai.persistence import Persistence
from linktools.ai.agent import AgentBinding, AgentCompiler
from linktools.ai.core import (
    ExecutionLineageKind,
    ExecutionStatus,
    Page,
    Principal,
    TenantAuthorizationPolicy,
)
from linktools.ai.model import create_model_binding
from linktools.ai.execution import ExecutionRequest
from linktools.ai.inputs import ExecutionContextArchive, RepositoryInstructionPayload
from linktools.ai.persistence import PersistenceDomain, PersistenceStorage
from linktools.ai.execution.events import LiveExecutionEventBroker
from linktools.ai.runtime._execution import (
    CancelEffectOutcome,
    DefaultExecutionService,
    _ExecutionRuntimeBridge,
)
from linktools.ai.persistence.objects import ObjectKeyFactory
from linktools.ai.persistence.contracts import ExecutionRecord, RuntimePayloadRef
from linktools.ai.spec import (
    AgentSpec,
    RepositoryInstructionDocument,
    RepositoryInstructions,
)
from linktools.ai.storage import StoredPayload
from ._runtime_test_helpers import execution_owner_fields


def _binding() -> AgentBinding:
    spec = AgentSpec("agent", model="model")
    models = {"model": create_model_binding(api="openai", model="gpt-test")}
    compiler = AgentCompiler(
        models=models, candidates=(), agents={spec.id: spec},
    )
    return compiler.bind(compiler.compile(spec))


class _Catalog:
    def binding(self, digest: str) -> AgentBinding:
        binding = _binding()
        assert digest == binding.binding_digest
        return binding


class _History:
    async def history(self, execution_id: str, *, tenant_id: str, cursor: str | None, limit: int, agent_run_seq: int | None = None, model_request_seq: int | None = None, step_index: int | None = None, tool_call_id: str | None = None, message_seq: int | None = None, part_index: int | None = None) -> Page[object]:
        del execution_id, tenant_id, cursor, limit
        return Page((), None)

    async def trace(self, execution_id: str, *, tenant_id: str, cursor: str | None, limit: int, agent_run_seq: int | None = None, model_request_seq: int | None = None, step_index: int | None = None, tool_call_id: str | None = None) -> Page[object]:
        del execution_id, tenant_id, cursor, limit
        return Page((), None)

    async def transcript(self, execution_id: str, *, tenant_id: str, cursor: str | None, limit: int) -> Page[object]:
        del execution_id, tenant_id, cursor, limit
        return Page((), None)


class _Launcher:
    def __init__(self, repository: object) -> None:
        self._repository = repository
        self.launches = 0

    async def prepare_start(
        self,
        request: ExecutionRequest,
        execution: ExecutionRecord,
        identity: object,
    ) -> ExecutionRecord:
        del request, identity
        started = replace(execution, status=ExecutionStatus.STARTED, revision=execution.revision + 1)
        await self._repository.compare_and_swap(
            execution.execution_id,
            tenant_id=self._repository.tenant_id,
            expected_revision=execution.revision,
            next_record=started,
        )
        return started

    async def launch(self, request: ExecutionRequest, execution: ExecutionRecord) -> None:
        del request, execution
        self.launches += 1

    async def cancel(self, execution: object, *, force: bool = False) -> CancelEffectOutcome:
        del execution
        return CancelEffectOutcome.CONFIRMED

    def worker_failure(self, execution_id: str, *, tenant_id: str):
        del execution_id, tenant_id
        return None


class _Resolver:
    def __init__(self, instructions: RepositoryInstructions) -> None:
        self.instructions = instructions
        self.calls: list[str] = []

    def validate(self, instructions: RepositoryInstructions) -> None:
        instructions.validate_limits()

    async def resolve(self, target: str, *, exclude_sources=frozenset()) -> RepositoryInstructions:
        del exclude_sources
        self.calls.append(target)
        return self.instructions


def _request(key: str) -> ExecutionRequest:
    return ExecutionRequest(
        user_prompt="work",
        principal=Principal("owner", "tenant"),
        idempotency_key=key,
        memory_scope="scope",
        mode="run",
        planning=False,
        thinking=False,
    )


def _pin(content: str) -> tuple[RepositoryInstructions, RuntimePayloadRef]:
    instructions = RepositoryInstructions(
        (RepositoryInstructionDocument("agents:AGENTS.md", ".", content),)
    )
    return (
        instructions,
        RepositoryInstructionPayload.capture(instructions, instructions.to_payload()).to_reference(PersistenceDomain.EXECUTION),
    )


def _parent(pin: RuntimePayloadRef | None) -> ExecutionRecord:
    now = datetime.now(timezone.utc)
    binding = _binding()
    return ExecutionRecord(
        execution_id="parent",
        session_id=None,
        parent_execution_id=None,
        root_execution_id="parent",
        previous_execution_id=None,
        fork_base_execution_id=None,
        lineage_kind=ExecutionLineageKind.RUN,
        status=ExecutionStatus.STARTED,
        revision=1,
        event_seq=0,
        agent_run_seq=1,
        error_code=None,
        safe_error_details={},
        created_at=now,
        updated_at=now,
        mode="run",
        planning=False,
        thinking=False,
        binding=binding.binding_contract,
        repository_instructions=pin,
        producer_generation=1,
        producer_claim_id="parent-owner",
        **execution_owner_fields(),
    )


async def _create_parent(state: Persistence, pin: RuntimePayloadRef | None) -> None:
    parent = _parent(pin)
    repository = state.execution.executions
    await repository.create_execution(parent)


def _service(
    state: Persistence,
    *,
    resolver: _Resolver | None,
    ids: tuple[str, ...],
    context_archive: ExecutionContextArchive | None = None,
) -> DefaultExecutionService:
    kwargs: dict[str, object] = {}
    if resolver is not None:
        kwargs.update(
            instruction_resolver=resolver,
            object_key_factory=ObjectKeyFactory("subagent-instructions"),
        )
    backend = _Launcher(state.execution.executions)
    runtime_bridge = _ExecutionRuntimeBridge()
    runtime_bridge.attach_runtime(backend)  # type: ignore[arg-type]
    return DefaultExecutionService(
        state.execution,
        state.object_store(PersistenceDomain.EXECUTION),
        TenantAuthorizationPolicy(),
        sessions=state.conversation.sessions,
        catalog=_Catalog(),
        compiler=object(),
        runtime_bridge=runtime_bridge,
        live_broker=LiveExecutionEventBroker(),
        operation_ids=iter(ids).__next__,
        history_reader=_History(),
        context_archive=context_archive,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_new_child_inherits_exact_parent_structured_pin_without_live_resolution() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="subagent-inherit", tenant_id="tenant")
    try:
        _, parent_pin = _pin("parent-v1")
        await _create_parent(state, parent_pin)
        resolver = _Resolver(_pin("live-root")[0])
        service = _service(state, resolver=resolver, ids=("child",))
        handle = await service.start_subagent(
            _binding().binding_digest,
            _request("child-key"),
            parent_execution_id="parent",
            parent_producer_generation=1,
            root_execution_id="parent",
            parent_invocation_id="delegate-call",
        )
        child = await state.execution.executions.get(handle.execution_id, tenant_id="tenant")
        assert child is not None
        assert child.repository_instructions == parent_pin
        assert resolver.calls == []
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_child_topology_comes_from_confirmed_admission_not_dispatcher() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="subagent-topology", tenant_id="tenant")
    try:
        await _create_parent(state, None)
        service = _service(state, resolver=None, ids=("child",))
        topology = []
        service._runtime_bridge.child_topology = lambda parent, generation, child: topology.append(
            (parent, generation, child, service._runtime_bridge.port.launches),
        )
        kwargs = {
            "parent_execution_id": "parent", "parent_producer_generation": 1,
            "root_execution_id": "parent", "parent_invocation_id": "delegate-call",
        }
        handle = await service.start_subagent(_binding().binding_digest, _request("child-key"), **kwargs)
        assert handle.execution_id == "child"
        assert topology == [("parent", 1, "child", 0)]
        assert await state.execution.executions.get(handle.execution_id, tenant_id="tenant") is not None
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_child_inherits_parent_context_instructions_after_source_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    from linktools.ai.execution import ExecutionInputContext
    from unittest.mock import AsyncMock

    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="subagent-context", tenant_id="tenant")
    try:
        instructions, parent_pin = _pin("accepted-parent")
        context = ExecutionInputContext.from_messages((), repository_instructions=instructions.to_payload())
        reference = RuntimePayloadRef(StoredPayload.inline_json(context.to_payload()), PersistenceDomain.EXECUTION)
        proposed = replace(_parent(parent_pin), input_context=reference)
        await state.execution.executions.create_execution(proposed)
        await state.execution.executions.create_execution(proposed)
        from linktools.ai.errors import AIError, ErrorCode
        with pytest.raises(AIError) as conflict:
            await state.execution.executions.create_execution(replace(proposed, planning=True))
        assert conflict.value.code is ErrorCode.STORAGE_CONFLICT
        parent = await state.execution.executions.get("parent", tenant_id="tenant")
        assert parent is not None and parent.repository_instructions is None
        resolver = _Resolver(_pin("changed-live-root")[0])
        service = _service(state, resolver=resolver, ids=("child",))
        monkeypatch.setattr(service._runtime_bridge.port, "load_input_repository_instructions", AsyncMock(return_value=instructions), raising=False)
        handle = await service.start_subagent(
            _binding().binding_digest, _request("child-context-key"),
            parent_execution_id="parent", parent_producer_generation=1,
            root_execution_id="parent", parent_invocation_id="delegate-call",
        )
        child = await state.execution.executions.get(handle.execution_id, tenant_id="tenant")
        assert child is not None and child.repository_instructions == parent_pin
        assert resolver.calls == []
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_instruction_aware_child_resolves_root_when_parent_pin_is_none() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="subagent-root", tenant_id="tenant")
    try:
        await _create_parent(state, None)
        root, _ = _pin("resolved-root")
        resolver = _Resolver(root)
        service = _service(state, resolver=resolver, ids=("child",))
        handle = await service.start_subagent(
            _binding().binding_digest,
            _request("child-key"),
            parent_execution_id="parent",
            parent_producer_generation=1,
            root_execution_id="parent",
            parent_invocation_id="delegate-call",
        )
        child = await state.execution.executions.get(handle.execution_id, tenant_id="tenant")
        assert child is not None and child.repository_instructions is not None
        assert RepositoryInstructionPayload.from_reference(child.repository_instructions).semantic_digest == StoredPayload.inline_json(
            root.to_payload()
        ).digest
        assert resolver.calls == ["."]
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_parent_pin", [False, True])
async def test_standalone_service_without_resolver_never_assigns_child_pin(with_parent_pin: bool) -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace=f"subagent-standalone-{with_parent_pin}", tenant_id="tenant")
    try:
        parent_pin = _pin("parent-v1")[1] if with_parent_pin else None
        await _create_parent(state, parent_pin)
        service = _service(state, resolver=None, ids=("child",))
        handle = await service.start_subagent(
            _binding().binding_digest,
            _request("child-key"),
            parent_execution_id="parent",
            parent_producer_generation=1,
            root_execution_id="parent",
            parent_invocation_id="delegate-call",
        )
        child = await state.execution.executions.get(handle.execution_id, tenant_id="tenant")
        assert child is not None
        assert child.repository_instructions is None
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_subagent_idempotent_replay_keeps_first_persisted_pin_after_live_root_changes() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="subagent-replay", tenant_id="tenant")
    try:
        await _create_parent(state, None)
        first, _ = _pin("first")
        resolver = _Resolver(first)
        service = _service(state, resolver=resolver, ids=("child", "unused"))
        request = _request("child-key")
        first_handle = await service.start_subagent(
            _binding().binding_digest,
            request,
            parent_execution_id="parent",
            parent_producer_generation=1,
            root_execution_id="parent",
            parent_invocation_id="delegate-call",
        )
        first_child = await state.execution.executions.get(first_handle.execution_id, tenant_id="tenant")
        assert first_child is not None and first_child.repository_instructions is not None
        first_pin = first_child.repository_instructions
        resolver.instructions = _pin("changed")[0]
        replay = await service.start_subagent(
            _binding().binding_digest,
            request,
            parent_execution_id="parent",
            parent_producer_generation=1,
            root_execution_id="parent",
            parent_invocation_id="delegate-call",
        )
        replay_child = await state.execution.executions.get(replay.execution_id, tenant_id="tenant")
        assert replay.execution_id == first_handle.execution_id
        assert replay_child is not None and replay_child.repository_instructions == first_pin
        assert resolver.calls == ["."]
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_context", (False, True))
async def test_child_retains_parent_rule_version_after_head_deletion(
    monkeypatch: pytest.MonkeyPatch, from_context: bool,
) -> None:
    from unittest.mock import AsyncMock
    from linktools.ai.asset import AssetKey
    from linktools.ai.core import canonical_json_bytes
    from linktools.ai.execution import ExecutionInputContext
    from .test_rule_context_storage import _archive, _assets, _rules

    async with _assets() as assets, Persistence.open(
        "subagent-rule", storage=PersistenceStorage.in_memory(), tenant_id="tenant",
    ) as state:
        key = AssetKey("rule", "parent.md")
        await assets.put(key, b"ACCEPTED_PARENT_RULE")
        instructions = await _rules(assets)
        archive = _archive(state, {"rules": assets})
        pin = await archive.prepare_repository_instruction_payload(instructions, source_domain=PersistenceDomain.EXECUTION)
        parent = _parent(pin)
        if from_context:
            context = ExecutionInputContext.from_messages((), repository_instructions=instructions.to_payload())
            parent = replace(parent, input_context=RuntimePayloadRef(
                StoredPayload.inline_json(context.to_payload()), PersistenceDomain.EXECUTION))
        await state.execution.executions.create_execution(parent)
        await assets.put(key, b"CHANGED_PARENT_RULE")
        await assets.delete(key)
        resolver = _Resolver(_pin("changed-live-root")[0])
        service = _service(state, resolver=resolver, ids=("child",), context_archive=archive)
        inherited = AsyncMock(return_value=instructions)
        monkeypatch.setattr(service._runtime_bridge.port, "load_input_repository_instructions", inherited, raising=False)
        handle = await service.start_subagent(
            _binding().binding_digest, _request("child-rule"), parent_execution_id="parent",
            parent_producer_generation=1, root_execution_id="parent", parent_invocation_id="delegate-call",
        )
        child = await state.execution.executions.get(handle.execution_id, tenant_id="tenant")
        assert child.repository_instructions == pin
        assert b"ACCEPTED_PARENT_RULE" not in canonical_json_bytes(pin.payload.decode())
        restored = await archive.load_repository_instruction_payload(child.repository_instructions)
        assert restored.to_payload() == instructions.to_payload()
        assert resolver.calls == []
        assert inherited.await_count == int(from_context)
