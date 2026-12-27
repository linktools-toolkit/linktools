#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from linktools.ai.task.engine import TaskEngine

from linktools.ai.persistence import Persistence
"""Immutable historical inputs are executable without their source graph."""
from ._runtime_test_helpers import model_features

import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from pathlib import Path

import asyncio

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability

import pytest


from linktools.ai.core import JsonValue, Principal, TaskStatus, canonical_json_bytes, canonical_sha256
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import AgentTaskInputContext, CaptureInputRequest, CaptureGraphRequest
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.persistence.captures import capture_record, capture_record_value, input_capture_key, read_capture_record
from linktools.ai.persistence.codec import decode_domain, decode_record, encode_domain
from linktools.ai.task import Task, TaskDependencyState, TaskGraph, TaskNode, TaskNodeContext, TaskNodeResultRef
from .test_task_mixed_node_reliability import _TaskTestModels


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_invocation_fields", (False, True))
async def test_captured_task_dependencies_outlive_source_execution(
    tmp_path: Path, extra_invocation_fields: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def source(context: TaskNodeContext[None]) -> JsonValue:
        return {"number": 17}

    async def target(context: TaskNodeContext[None]) -> JsonValue:
        return {"value": (await context.read_dependency("alias"))["number"], "input": dict(context.input)}

    producer = Task("capture.source", source, effect_policy="none")
    consumer = Task("capture.target", target, effect_policy="none")
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    async with Persistence.open('input-capture', storage=storage) as persistence_34, Runtime.open(persistence=persistence_34, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_34, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        principal = Principal("capture", runtime.tenant_id)
        engine = runtime_engine.with_definitions(producer, consumer)
        source_run = await engine.start(TaskGraph("source-graph", (
            TaskNode("source", task=producer),
            TaskNode("target", ("source",), task=consumer, input={"original": True},
                     input_refs={"alias": TaskNodeResultRef("source")}),
        )), idempotency_key="capture-source-graph-0001", principal=principal)
        result = (await source_run.wait()).result
        assert result.status is TaskStatus.SUCCEEDED
        execution = await source_run.execution("target")
        if extra_invocation_fields:
            state = runtime._state.task.tasks.state_store
            key = input_capture_key("input-capture", principal.tenant_id, "invocation", execution.execution_id)
            record = await read_capture_record(state, namespace="input-capture", tenant_id=principal.tenant_id, key=key)
            assert record is not None
            payload = dict(capture_record_value(record))
            payload["dependency_results"] = {"$mapping": [["source", {
                "$dataclass": "task_dependency_result",
                "fields": {"result_digest": "0" * 64, "execution_id": "unused"},
            }]]}
            changed = capture_record("input-capture", principal.tenant_id, key, payload,
                                     storage_revision=record.storage_revision + 1)
            assert await state.mutate(lambda transaction: transaction.replace_record(
                changed, expected_storage_revision=record.storage_revision))
        from linktools.ai.inputs import _input_capture

        body = {"number": 17}
        digest = canonical_sha256(body)
        body_hashes = 0

        def observe_hash(value: JsonValue) -> str:
            nonlocal body_hashes
            if value == body:
                body_hashes += 1
            return canonical_sha256(value)

        monkeypatch.setattr(_input_capture, "canonical_sha256", observe_hash)

        captures = runtime_engine.inputs
        read_result = captures._execution.result

        async def mismatched_result(*args, **kwargs):
            return replace(await read_result(*args, **kwargs), output={"number": 18})

        with monkeypatch.context() as patch:
            patch.setattr(captures._execution, "result", mismatched_result)
            with pytest.raises(AIError) as mismatch:
                await captures.capture_input(execution.execution_id,
                    CaptureInputRequest(principal, "capture-task-input-0001", "clean"))
            assert mismatch.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
            assert mismatch.value.safe_details["reason"] == "dependency_result_digest_mismatch"
            state = runtime._state.task.tasks.state_store
            key = input_capture_key("input-capture", principal.tenant_id, "result", digest)
            assert await read_capture_record(state, namespace="input-capture", tenant_id=principal.tenant_id, key=key) is None

        capture = await runtime_engine.inputs.capture_input(execution.execution_id,
            CaptureInputRequest(principal, "capture-task-input-0001", "clean"))
        assert body_hashes == 2  # The source and its input alias each capture one digest.
        rerun = await engine.start(TaskGraph("rerun-graph", (
            TaskNode("target", task=consumer, input_capture=capture),
        )), idempotency_key="capture-rerun-graph-0001", principal=principal)
        assert ((await rerun.wait()).result).status is TaskStatus.SUCCEEDED
        assert await rerun.result("target") == {"value": 17, "input": {"original": True}}
        assert await source_run.result("target") == await rerun.result("target")

        prepared = await runtime_engine.inputs.task_input(capture, principal=principal)
        body_hashes = 0
        assert await runtime_engine.inputs.find_dependency(prepared, "alias", principal=principal) == (True, body)
        assert body_hashes == 1

        state = runtime._state.task.tasks.state_store
        key = input_capture_key("input-capture", principal.tenant_id, "result", digest)
        record = await read_capture_record(state, namespace="input-capture", tenant_id=principal.tenant_id, key=key)
        assert record is not None
        changed = capture_record("input-capture", principal.tenant_id, key, {"number": 18},
                                 storage_revision=record.storage_revision + 1)
        assert await state.mutate(lambda transaction: transaction.replace_record(
            changed, expected_storage_revision=record.storage_revision))
        with pytest.raises(AIError) as raised:
            await runtime_engine.inputs.find_dependency(prepared, "alias", principal=principal)
        assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert raised.value.safe_details["reason"] == "captured_content_digest_mismatch"


@pytest.mark.asyncio
async def test_capture_permission_denied_by_default() -> None:
    async with Persistence.open('capture-default-deny', storage=PersistenceStorage.in_memory()) as persistence_73, Runtime.open(persistence=persistence_73, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_73, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        with pytest.raises(AIError) as raised:
            await runtime_engine.inputs.capture_input("unknown", CaptureInputRequest(runtime.default_principal, "capture-denied-0001", "clean"))
        assert raised.value.code is ErrorCode.AUTHORIZATION_DENIED


@pytest.mark.asyncio
async def test_agent_capture_fixed_and_reproject_inputs(tmp_path: Path) -> None:
    from linktools.ai.runtime import RuntimeFeatures
    from linktools.ai.inputs import AgentTaskInput

    group = RuntimeFeatures("capture")
    group.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
    calls = []

    async def build(context: AgentTaskInputContext) -> str:
        calls.append(context.input["name"])
        return "Hello " + context.input["name"]

    async with Persistence.open('agent-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_92, Runtime.open(persistence=persistence_92, features=model_features(_TaskTestModels(), group)) as runtime, TaskEngine.open(persistence=persistence_92, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        principal = Principal("capture", runtime.tenant_id)
        task = Task.from_agent("capture.agent", runtime.agents.get(), build_input=build)
        engine = runtime_engine.with_definitions(task)
        run = await engine.start(TaskGraph("agent-source", (TaskNode("a", task=task,
            input=AgentTaskInput(parameters={"name": "Ada"})),)), principal=principal, idempotency_key="agent-capture-source-0001")
        assert ((await run.wait()).result).status is TaskStatus.SUCCEEDED
        execution = await run.execution("a")
        capture = await runtime_engine.inputs.capture_input(execution.execution_id, CaptureInputRequest(principal, "agent-capture-input-0001", "clean"))
        assert (await runtime_engine.inputs.read_agent(capture, principal=principal)).prompt == "Hello Ada"
        fixed = await runtime_engine.inputs.task_input(capture, principal=principal)
        rerun = await engine.start(TaskGraph("agent-fixed", (TaskNode("a", task=task, input_capture=fixed),)), principal=principal, idempotency_key="agent-capture-fixed-0001")
        assert ((await rerun.wait()).result).status is TaskStatus.SUCCEEDED
        assert calls == ["Ada"]
        reproject = await runtime_engine.inputs.task_input(capture, principal=principal, input_mode="reproject_input")
        assert await runtime_engine.inputs.task_input(capture, principal=principal, input_mode="reproject_input") == reproject
        assert reproject != fixed
        rerun = await engine.start(TaskGraph("agent-reproject", (TaskNode("a", task=task, input_capture=reproject),)), principal=principal, idempotency_key="agent-capture-reproject-0001")
        assert ((await rerun.wait()).result).status is TaskStatus.SUCCEEDED
        assert calls == ["Ada", "Ada"]
        restored_capture = await runtime_engine.inputs.read_agent(capture, principal=principal)
        restored_capture.require_importable()
        restored = Task.from_agent("capture.restored", runtime.agents.restore(restored_capture.binding))
        restored_run = await runtime_engine.with_definitions(restored).start(TaskGraph("agent-restored", (TaskNode("a", task=restored,
            input=AgentTaskInput("different case")),)), principal=principal, idempotency_key="agent-capture-restored-0001")
        assert ((await restored_run.wait()).result).status is TaskStatus.SUCCEEDED
        restored_execution = await restored_run.execution("a")
        restored_capture = await runtime_engine.inputs.capture_input(restored_execution.execution_id, CaptureInputRequest(principal, "agent-capture-restored-input-0001", "clean"))
        assert (await runtime_engine.inputs.read_agent(restored_capture, principal=principal)).prompt == "different case"
        contextual = await runtime_engine.inputs.capture_input(execution.execution_id, CaptureInputRequest(principal, "agent-captured-context-0001"))
        assert (await runtime_engine.inputs.read_agent(contextual, principal=principal)).input_context.model_messages() == ()


@pytest.mark.asyncio
async def test_graph_capture_keeps_frozen_results_across_restart(tmp_path: Path) -> None:
    async def source(context: TaskNodeContext[None]) -> JsonValue:
        return "frozen value"

    async def read(context: TaskNodeContext[None]) -> JsonValue:
        return await context.read_dependency("frozen")

    producer = Task("frozen.source", source, effect_policy="none")
    consumer = Task("frozen.consumer", read, effect_policy="none")
    async with Persistence.open('graph-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_131, Runtime.open(persistence=persistence_131, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_131, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        principal = Principal("capture", runtime.tenant_id)
        engine = runtime_engine.with_definitions(producer, consumer)
        first = await engine.start(TaskGraph("external", (
            TaskNode("value", task=producer),
            TaskNode("read", ("value",), task=consumer, input_refs={"frozen": TaskNodeResultRef("value")}),
        )), principal=principal, idempotency_key="capture-external-0001")
        assert ((await first.wait()).result).status is TaskStatus.SUCCEEDED
        source_execution = await first.execution("read")
        input_ref = await runtime_engine.inputs.capture_input(source_execution.execution_id,
            CaptureInputRequest(principal, "frozen-case-0001", "clean"))
        capture_service = runtime_engine.inputs
        second = await engine.start(TaskGraph("consumer", (TaskNode("read", task=consumer, input_capture=input_ref),)), principal=principal, idempotency_key="capture-consumer-0001")
        assert ((await second.wait()).result).status is TaskStatus.SUCCEEDED
        request = CaptureGraphRequest(principal, "界" * 42 + "ab")
        graph_capture = await runtime_engine.inputs.capture_graph("consumer", request)
        assert await runtime_engine.inputs.capture_graph("consumer", request) == graph_capture
        independent = await runtime_engine.inputs.capture_graph(
            "consumer", CaptureGraphRequest(principal, "界" * 42 + "ac"))
        assert independent != graph_capture
        template = await capture_service.read_graph(graph_capture, principal=principal)
        assert template.task_contracts
    async with Persistence.open('graph-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_148, Runtime.open(persistence=persistence_148, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_148, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        template = await runtime_engine.inputs.read_graph(graph_capture, principal=principal)
        replay = await runtime_engine.with_definitions(consumer).start(TaskGraph("consumer-replay", template.nodes), principal=principal, idempotency_key="capture-consumer-replay-0001")
        assert ((await replay.wait()).result).status is TaskStatus.SUCCEEDED
        assert await replay.result("read") == "frozen value"


def test_legacy_failed_dependency_without_execution_keeps_its_wire_identity() -> None:
    previous = {
        "$dataclass": "task_dependency_state",
        "fields": {
            "status": {"$enum": "task_status", "value": "FAILED"},
            "result_digest": None,
            "error_code": "MODEL_UNAVAILABLE",
            "error_digest": None,
        },
    }
    restored = decode_domain(previous, TaskDependencyState)
    assert restored.execution_id is None
    assert encode_domain(restored) == previous


@pytest.mark.asyncio
async def test_capture_preserves_failed_dependency_states(tmp_path: Path) -> None:
    async def fail(context: TaskNodeContext[None]) -> JsonValue:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)

    seen: list[tuple[str | None, str | None]] = []

    async def collect(context: TaskNodeContext[None]) -> JsonValue:
        with pytest.raises(AIError) as raised:
            await context.read_dependency("failed")
        assert raised.value.code is ErrorCode.TASK_DEPENDENCY_FAILED
        seen.append((context.dependency_states["failed"].execution_id, context.dependency_states["blocked"].execution_id))
        return {name: value.status.value for name, value in context.dependency_states.items()}

    failure = Task("capture.failure", fail, effect_policy="none")
    collector = Task("capture.collect", collect, effect_policy="none")
    async with Persistence.open('failed-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_168, Runtime.open(persistence=persistence_168, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_168, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        principal = Principal("capture", runtime.tenant_id)
        engine = runtime_engine.with_definitions(failure, collector)
        source = await engine.start(TaskGraph("failed-source", (
            TaskNode("failed", task=failure, failure_policy="isolate"),
            TaskNode("blocked", ("failed",), task=failure, failure_policy="isolate"),
            TaskNode("collect", ("failed", "blocked"), task=collector, dependency_policy="all_terminal"),
        )), principal=principal, idempotency_key="capture-failure-0001")
        await source.wait()
        failed = await source.execution("failed")
        execution = await source.execution("collect")
        assert seen == [(failed.execution_id, None)]
        reference = await runtime_engine.inputs.capture_input(execution.execution_id,
            CaptureInputRequest(principal, "failed-input-0001", "clean"))
        prepared = await runtime_engine.inputs.task_input(reference, principal=principal)
        retained = await runtime_engine.inputs.read_task(prepared, principal=principal)
        failed_source = next(item for item in retained.dependencies if item.name == "failed")
        assert failed_source.state.execution_id == failed.execution_id
        assert failed_source.source_ref is failed_source.body_digest is None
        with pytest.raises(AIError) as denied:
            await runtime.executions.inspect(failed_source.state.execution_id, principal=Principal("other", principal.tenant_id))
        assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED
        replay = await engine.start(TaskGraph("failed-replay", (TaskNode("collect", task=collector, input_capture=reference),)),
            principal=principal, idempotency_key="failed-replay-0001")
        assert ((await replay.wait()).result).status is TaskStatus.SUCCEEDED
        assert await replay.result("collect") == {"failed": "FAILED", "blocked": "BLOCKED"}
        assert seen == [(failed.execution_id, None), (failed.execution_id, None)]


@pytest.mark.asyncio
async def test_subagent_capture_runs_as_independent_execution(tmp_path: Path) -> None:
    from linktools.ai.runtime import RuntimeFeatures
    from linktools.ai.inputs import AgentTaskInput
    from linktools.ai.execution import ExecutionRequest

    entered = asyncio.Event()
    release = asyncio.Event()

    class ParentBarrier(AbstractCapability):
        id = "test.parent-barrier"

        async def before_run(self, ctx: RunContext) -> None:
            if not entered.is_set():
                entered.set()
                await release.wait()

    group = RuntimeFeatures("capture-child")
    group.capability(ParentBarrier(), scope="runtime")
    group.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
    group.agent("child", model="default", system_prompt="Captured child instructions", allow_tools=(), allow_skills=(), allow_subagents=())
    async with Persistence.open('subagent-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_194, Runtime.open(persistence=persistence_194, features=model_features(_TaskTestModels(), group)) as runtime, TaskEngine.open(persistence=persistence_194, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        principal = Principal("capture", runtime.tenant_id)
        parent = await runtime.agents.get().start("parent input", principal=principal)
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            head = await runtime._state.execution.executions.get(parent.execution_id, tenant_id=runtime.tenant_id)
            assert head is not None
            child_agent = runtime.agents.get("child")
            compiled = runtime._compiled_agent(child_agent.id, child_agent.revision, child_agent.compiled)
            binding = runtime._compiler.bind_subagent(compiled)
            child = await runtime._execution_service.start_subagent(binding.binding_digest,
                ExecutionRequest(user_prompt="accepted child input", principal=principal, idempotency_key="child-input-0001",
                                 memory_scope=None, mode="run", planning=False, thinking=False),
                parent_execution_id=parent.execution_id, root_execution_id=parent.execution_id,
                parent_producer_generation=head.producer_generation,
                parent_invocation_id="source-invocation", binding_contract=binding.binding_contract)
            await runtime.executions.wait(child.execution_id, principal=principal)
        finally:
            release.set()
        await parent.wait()
        reference = await runtime_engine.inputs.capture_input(child.execution_id,
            CaptureInputRequest(principal, "capture-child-input-0001"))
        value = await runtime_engine.inputs.read_agent(reference, principal=principal)
        assert value.prompt == "accepted child input"
        assert value.source_invocation_id == "source-invocation"
        restored_capture = await runtime_engine.inputs.read_agent(reference, principal=principal)
        restored_capture.require_importable()
        restored = Task.from_agent("restored.child", runtime.agents.restore(restored_capture.binding))
        run = await runtime_engine.with_definitions(restored).start(TaskGraph("child-standalone", (
            TaskNode("child", task=restored, input=AgentTaskInput(value.prompt, input_context=value.input_context)),
        )), principal=principal, idempotency_key="child-standalone-0001")
        assert ((await run.wait()).result).status is TaskStatus.SUCCEEDED
        execution = await run.execution("child")
        fresh = await runtime.executions.inspect(execution.execution_id, principal=principal)
        source = await runtime.executions.inspect(child.execution_id, principal=principal)
        assert fresh.parent_execution_id is None
        assert fresh.agent_id == "child"
        assert source.parent_execution_id == parent.execution_id
        assert fresh.execution_id != child.execution_id


@pytest.mark.asyncio
async def test_snapshot_copies_capture_closure_and_rejects_missing_body(tmp_path: Path) -> None:
    import json
    from linktools.ai.core import canonical_json_bytes, canonical_sha256
    from linktools.ai.persistence.snapshots import SnapshotLimits
    from linktools.ai.storage import InMemoryObjectStore, ObjectRef

    async def producer(context: TaskNodeContext[None]) -> JsonValue:
        return "owned result"

    async def consumer(context: TaskNodeContext[None]) -> JsonValue:
        return await context.read_dependency("input")

    make = Task("snapshot.make", producer, effect_policy="none")
    use = Task("snapshot.use", consumer, effect_policy="none")
    root = tmp_path / "source"
    principal = Principal("capture", "default")
    async with Persistence.open('snapshot-capture', storage=PersistenceStorage.from_root(root, exclusive_writer=True)) as persistence_243, Runtime.open(persistence=persistence_243, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_243, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        engine = runtime_engine.with_definitions(make, use)
        first = await engine.start(TaskGraph("source", (
            TaskNode("make", task=make),
            TaskNode("use", ("make",), task=use, input_refs={"input": TaskNodeResultRef("make")}),
        )), principal=principal, idempotency_key="snapshot-source-0001")
        await first.wait()
        source = await first.execution("use")
        capture = await runtime_engine.inputs.capture_input(source.execution_id, CaptureInputRequest(principal, "snapshot-capture-0001", "clean"))
        second = await engine.start(TaskGraph("captured", (TaskNode("use", task=use, input_capture=capture),)),
            principal=principal, idempotency_key="snapshot-captured-0001")
        assert ((await second.wait()).result).status is TaskStatus.SUCCEEDED
    archive = InMemoryObjectStore("capture-archive")
    storage = Persistence(PersistenceStorage.from_root(root, exclusive_writer=True))
    await storage.initialize(namespace="snapshot-capture", tenant_id="default", read_only=True)
    limits = SnapshotLimits(max_entries=4096, max_bytes=16 * 1024 * 1024)
    try:
        snapshot = await storage.export_snapshot(object_store=archive, limits=limits)
    finally:
        await storage.close()
    restored_root = tmp_path / "restored"
    await Persistence.restore_snapshot(snapshot, object_store=archive, root=restored_root, limits=limits)
    async with Persistence.open('snapshot-capture', storage=PersistenceStorage.from_root(restored_root)) as persistence_265, Runtime.open(persistence=persistence_265, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_265, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        replay = await runtime_engine.with_definitions(use).start(TaskGraph("fresh", (TaskNode("use", task=use, input_capture=capture),)),
            principal=principal, idempotency_key="snapshot-fresh-0001")
        assert ((await replay.wait()).result).status is TaskStatus.SUCCEEDED
        assert await replay.result("use") == "owned result"
    chunks = [chunk async for chunk in archive.open(snapshot.key)]
    manifest = json.loads(b"".join(chunks))
    records = manifest["domains"]["task"]["records"]
    retained = [item for item in records if not decode_record(item).sort_key.startswith(b"v1/input-capture/result/")]
    assert len(retained) < len(records)
    manifest["domains"]["task"]["records"] = retained
    data = canonical_json_bytes(manifest)
    digest = canonical_sha256(manifest)

    async def damaged_chunks() -> AsyncIterator[bytes]:
        yield data

    await archive.put("damaged", damaged_chunks(), expected_size=len(data), expected_digest=digest)
    with pytest.raises(AIError) as raised:
        await Persistence.restore_snapshot(ObjectRef(archive.store_id, "damaged", digest, len(data)), object_store=archive,
                                              root=tmp_path / "damaged", limits=limits)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_task_capture_preserves_raw_input_and_projects_only_when_requested(tmp_path: Path) -> None:
    counts = {"source": 0, "candidate": 0}

    def original(value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        counts["source"] += 1
        return {"value": value["value"] + 1}

    def candidate(value: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
        counts["candidate"] += 1
        return {"value": value["value"] + 10}

    async def echo(context: TaskNodeContext[None]) -> JsonValue:
        return dict(context.input)

    source = Task("raw.source", echo, normalize=original, effect_policy="none")
    target = Task("raw.candidate", echo, normalize=candidate, effect_policy="none")
    async with Persistence.open('raw-capture', storage=PersistenceStorage.from_root(tmp_path, exclusive_writer=True)) as persistence_303, Runtime.open(persistence=persistence_303, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_303, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        principal = Principal("capture", runtime.tenant_id)
        engine = runtime_engine.with_definitions(source, target)
        run = await engine.start(TaskGraph("raw-source", (TaskNode("node", task=source, input={"value": 1}),)),
            principal=principal, idempotency_key="raw-source-0001")
        assert ((await run.wait()).result).status is TaskStatus.SUCCEEDED
        execution = await run.execution("node")
        capture = await runtime_engine.inputs.capture_input(execution.execution_id, CaptureInputRequest(principal, "raw-capture-0001", "clean"))
        contract = await runtime_engine.inputs.read_task(capture, principal=principal)
        assert dict(contract.original_input) == {"value": 1}
        assert dict(contract.input) == {"value": 2}
        fixed = await engine.start(TaskGraph("raw-fixed", (TaskNode("node", task=target, input_capture=capture),)),
            principal=principal, idempotency_key="raw-fixed-0001")
        assert ((await fixed.wait()).result).status is TaskStatus.SUCCEEDED
        assert await fixed.result("node") == {"value": 2}
        assert counts["candidate"] == 0
        reproject = await runtime_engine.inputs.task_input(capture, principal=principal, input_mode="reproject_input")
        assert await runtime_engine.inputs.task_input(capture, principal=principal, input_mode="reproject_input") == reproject
        assert reproject != fixed
        rerun = await engine.start(TaskGraph("raw-reproject", (TaskNode("node", task=target, input_capture=reproject),)),
            principal=principal, idempotency_key="raw-reproject-0001")
        assert ((await rerun.wait()).result).status is TaskStatus.SUCCEEDED
        assert await rerun.result("node") == {"value": 11}
        assert counts["candidate"] == 1


@pytest.mark.asyncio
async def test_capture_reads_keep_owner_and_storage_tenant_authorization() -> None:
    async with Persistence.open('capture-owner', storage=PersistenceStorage.in_memory()) as persistence_329, Runtime.open(persistence=persistence_329, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_329, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        owner = Principal("owner", runtime.tenant_id)
        other = Principal("other", runtime.tenant_id)
        capture = await runtime_engine.inputs.create_agent_input("private prompt", principal=owner, idempotency_key="owner-input-0001")
        with pytest.raises(AIError) as raised:
            await runtime_engine.inputs.read_agent(capture, principal=other)
        assert raised.value.code is ErrorCode.AUTHORIZATION_DENIED
        with pytest.raises(AIError) as raised:
            await runtime_engine.inputs.create_agent_input("foreign", principal=Principal("owner", "different"), idempotency_key="foreign-input-0001")
        assert raised.value.code is ErrorCode.AUTHORIZATION_DENIED


@pytest.mark.asyncio
async def test_graph_capture_authorizes_admitted_owner_before_copying_inputs() -> None:
    async def echo(context: TaskNodeContext[None]) -> JsonValue:
        return dict(context.input)

    task = Task("private.graph", echo, effect_policy="none")
    async with Persistence.open('graph-capture-owner', storage=PersistenceStorage.in_memory()) as persistence_347, Runtime.open(persistence=persistence_347, features=model_features(_TaskTestModels())) as runtime, TaskEngine.open(persistence=persistence_347, context=runtime.context, authorization=runtime._execution_service._authorization) as runtime_engine:
        owner = Principal("owner", runtime.tenant_id)
        other = Principal("other", runtime.tenant_id)
        run = await runtime_engine.with_definitions(task).start(TaskGraph("private-source", (TaskNode("input", task=task, input={"secret": "owner input"}),)),
                                                  principal=owner, idempotency_key="private-source-0001")
        assert ((await run.wait()).result).status is TaskStatus.SUCCEEDED
        execution = await run.execution("input")
        with pytest.raises(AIError) as raised:
            await runtime_engine.inputs.capture_input(execution.execution_id, CaptureInputRequest(other, "steal-input-0001", "clean"))
        assert raised.value.code is ErrorCode.AUTHORIZATION_DENIED
        with pytest.raises(AIError) as raised:
            await runtime_engine.inputs.capture_graph("private-source", CaptureGraphRequest(other, "steal-graph-0001", context_policy="clean"))
        assert raised.value.code is ErrorCode.AUTHORIZATION_DENIED
        captured = await runtime_engine.inputs.capture_graph("private-source", CaptureGraphRequest(owner, "own-graph-0001", context_policy="clean"))
        assert (await runtime_engine.inputs.read_graph(captured, principal=owner)).nodes[0].input["secret"] == "owner input"
