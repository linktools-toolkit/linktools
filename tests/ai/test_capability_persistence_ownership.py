#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from tests.ai._runtime_test_helpers import native_checkpoint, seed_native_snapshot
"""Capability-owned persistence preserves isolated reads and committed context."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from linktools.ai.persistence import Persistence
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.storage import InMemoryCacheBackend
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence._checkpoint_persistence import CheckpointPersistence
from linktools.ai.persistence._conversation_persistence import ConversationPersistence
from linktools.ai.persistence._execution_repository import ExecutionRepositoryImpl
from linktools.ai.persistence._memory import InMemoryStateStorageGroup, InMemoryStateStore
from linktools.ai.persistence._model_interaction_store import ModelInteractionStateStepArchive
from linktools.ai.persistence._staging_step_archive import InMemoryStepArchive, StagingAgentRunStore
from linktools.ai.persistence._step_archive import StateStepArchive
from linktools.ai.persistence._step_archive_lock import _AgentRunHistoryLock
from linktools.ai.persistence._step_contracts import AgentRunCheckpoint, AgentRunRecord, StepEvent
from linktools.ai.persistence.state import StateTransactionNestingError
from linktools.ai.persistence.runs import RuntimeAgentRunStore
from linktools.ai.persistence import _trace_persistence
from linktools.ai.persistence._trace_persistence import TracePersistence

from .test_pending_turn_commit import _commit, _pending_turn, _turn_state
from .test_incremental_projection_boundaries import _storage
from .test_step_projection import _execution

pytestmark = pytest.mark.asyncio


async def test_conversation_owners_isolate_identical_run_ids_and_preserve_context() -> None:
    archives = [InMemoryStepArchive(PersistenceDomain.CONVERSATION) for _ in range(2)]
    for archive in archives:
        await archive.initialize()
    try:
        for archive, answer in zip(archives, ("first", "second")):
            messages = [ModelRequest(parts=[UserPromptPart("question")]),
                        ModelResponse(parts=[TextPart(answer)])]
            await archive.materialize_checkpoint(
                AgentRunRecord("same-run"), AgentRunCheckpoint("same-run", 1, messages),
            )
        for archive, answer in zip(archives, ("first", "second")):
            owner = ConversationPersistence(archive)
            request = dict(history_id=None, agent_run_id="same-run", tenant_id="tenant")
            messages = [message async for message in owner.iter_conversation_messages(**request)]
            assert len(messages) == await owner.conversation_message_count(**request) == 2
            assert messages[-1].parts == [TextPart(answer)]
            assert [message async for message in owner.iter_conversation_message_range(
                **request, start=1, end=2,
            )] == messages[1:]
            assert await owner.load_conversation_model_context(**{key: value for key, value in request.items() if key != "history_id"}) == tuple(messages)
    finally:
        for archive in archives:
            await archive.close()


async def test_conversation_owner_reads_committed_state_without_changing_cursor(tmp_path: Path) -> None:
    async with _turn_state("memory", tmp_path) as state:
        turn = _pending_turn(state)
        await _commit(state, turn)
        owner = ConversationPersistence(state.storage.run_store.read_store(PersistenceDomain.CONVERSATION))
        request = dict(history_id="history", agent_run_id=turn.run.agent_run_id, tenant_id="tenant")
        before = await state.storage.conversation.sessions.get("session", tenant_id="tenant")
        assert [message async for message in owner.iter_conversation_messages(**request)] == turn.checkpoint.messages
        assert await owner.conversation_message_count(**request) == 2
        assert [message async for message in owner.iter_conversation_message_range(
            **request, start=1, end=2,
        )] == turn.checkpoint.messages[1:]
        assert await owner.load_conversation_model_context(
            agent_run_id=turn.run.agent_run_id, tenant_id="tenant",
            checkpoint_sequence=before.continuation.checkpoint_sequence,
            projection_digest=before.continuation.projection_digest,
        ) == tuple(turn.checkpoint.messages)
        assert await state.storage.conversation.sessions.get("session", tenant_id="tenant") == before


async def test_sql_conversation_owner_reads_committed_state_without_changing_cursor(tmp_path: Path) -> None:
    from linktools.ai.core import ExecutionStatus, TenantAuthorizationPolicy
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime, RuntimeFeatures

    from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features

    class HostAuthorization(TenantAuthorizationPolicy):
        """Authorize this host's synthetic native session."""

    seen = []

    async def model(messages, _info):
        seen.append([part.content for message in messages for part in message.parts
                     if isinstance(part, (UserPromptPart, TextPart))])
        return ModelResponse(parts=[TextPart(f"answer-{len(seen)}")])

    features = RuntimeFeatures("cursor-owner")
    features.agent("default", model="default", allow_tools=())
    model_features(_Models(_UsageFunctionModel(model)), features)
    async with (
        Persistence.open("cursor-owner", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as state,
        Runtime.open(persistence=state, features=features, authorization=HostAuthorization()) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        for index in (1, 2):
            turn = await runtime.sessions.start_turn(
                "session", f"question-{index}", agent="default", principal=principal, idempotency_key=f"turn-{index}",
            )
            assert (await turn.wait_final(timeout_seconds=5)).status is ExecutionStatus.SUCCEEDED
        before = dict(await state.session_turns.get_session("session"))
        latest = await runtime.sessions.timeline("session", principal=principal, limit=1)
        older = await runtime.sessions.timeline("session", principal=principal, cursor=latest["next_cursor"], limit=1)
        assert [item["output"]["text"] for page in (older, latest) for item in page["items"]] == ["answer-1", "answer-2"]
        assert dict(await state.session_turns.get_session("session")) == before
        assert seen == [["question-1"], ["question-1", "answer-1", "question-2"]]


@pytest.mark.asyncio
async def test_state_conversation_reads_require_history_identity(tmp_path: Path) -> None:
    async with _turn_state("memory", tmp_path) as state:
        owner = ConversationPersistence(state.storage.run_store.read_store(PersistenceDomain.CONVERSATION))
        request = dict(history_id=None, agent_run_id="run", tenant_id="tenant")
        with pytest.raises(AIError) as missing:
            await owner.load_conversation_model_context(**{key: value for key, value in request.items() if key != "history_id"})
        assert missing.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        with pytest.raises(AIError) as missing:
            await owner.conversation_message_count(**request)
        assert missing.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        with pytest.raises(AIError) as missing:
            _ = [message async for message in owner.iter_conversation_messages(**request)]
        assert missing.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("complete", (False, True))
async def test_checkpoint_owner_requires_complete_official_snapshot(complete: bool) -> None:
    staging = StagingAgentRunStore()
    await staging.initialize()
    try:
        native = native_checkpoint().store
        owner = CheckpointPersistence(staging, native_checkpoints=lambda _run: True)
        owner.bind_step_store(native)
        messages = [ModelRequest(parts=[UserPromptPart("question")], run_id="recovery")]
        await seed_native_snapshot(
            native, run_id="recovery", messages=messages,
            state="complete" if complete else "interrupted",
        )
        before = await native.latest_snapshot(run_id="recovery", include_interrupted=True)
        if complete:
            await owner.materialize_recovery_checkpoint(agent_run_id="recovery", require_complete=True)
            assert (await owner.reader.latest_checkpoint(agent_run_id="recovery")).messages == messages
        else:
            with pytest.raises(AIError) as interrupted:
                await owner.materialize_recovery_checkpoint(agent_run_id="recovery", require_complete=True)
            assert interrupted.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert await native.latest_snapshot(run_id="recovery", include_interrupted=True) == before
        assert await staging.get_agent_run(agent_run_id="recovery") is None
    finally:
        await staging.close()


async def test_trace_pressure_and_timer_lifetimes_are_isolated_between_owners() -> None:
    writes: list[tuple[str, str]] = []
    published = asyncio.Event()
    owners: dict[str, TracePersistence] = {}
    tasks: set[asyncio.Task[object]] = set()

    async def ready() -> None:
        pass

    def make_owner(name: str) -> TracePersistence:
        captures = 0
        run = AgentRunRecord("same-run")

        async def capture(agent_run_id, *, execution_id, producer_generation):
            from linktools.ai.persistence._projection_payload import encode_projection_payload
            from linktools.ai.persistence._step_projection_contracts import CapturedExecutionProjection
            from linktools.ai.persistence._transcript_staging import StagedTranscript

            nonlocal captures
            captures += 1
            return encode_projection_payload(CapturedExecutionProjection(
                run, (), (), 0, 0, 0, 0, producer_generation=producer_generation,
                transcript=StagedTranscript((), ModelResponse(parts=[TextPart(str(captures))]), ("part:0",)),
            ))

        async def publish(captured, *, execution_id):
            await flush(captured.run.agent_run_id, execution_id=execution_id)

        async def flush(
            agent_run_id: str, *, execution_id: str,
            producer_generation: int | None = None, deferred: bool = False,
        ) -> None:
            writes.append((name, execution_id))
            owners[name].dirty.discard(agent_run_id)
            published.set()

        return TracePersistence(
            None, history_lock=_AgentRunHistoryLock(), ensure_ready=ready,
            require_mutable=lambda _run: None, has_flight=lambda _run: False,
            capture=capture, publish=publish, flush_boundary=flush, background_tasks=tasks,
        )

    owners.update((name, make_owner(name)) for name in ("first", "second"))
    try:
        for name, owner in owners.items():
            owner.configure("same-run", buffer=InMemoryCacheBackend(max_bytes=1024 * 1024), flush_interval=60.0)
            owner.mark_dirty("same-run")
            await owner.defer("same-run", execution_id=name, producer_generation=1)
        for _ in range(_trace_persistence.DEFAULT_TRACE_BATCH_SIZE - 1):
            owners["first"].mark_dirty("same-run")
            await owners["first"].defer("same-run", execution_id="first", producer_generation=1)
        await asyncio.wait_for(published.wait(), 2)
        assert writes == [("first", "first")]
        assert owners["second"].dirty == {"same-run"}
        assert len(owners["second"]._buffers["same-run"].pending) == 1
        await asyncio.wait_for(owners["first"].settle_buffers(), 1)
        assert not owners["second"]._buffers["same-run"].paused
        assert writes == [("first", "first")]
    finally:
        for owner in owners.values():
            owner.dirty.clear()
            await asyncio.wait_for(owner.settle_buffers(), 1)
        await asyncio.sleep(0)
        assert not tasks


@asynccontextmanager
async def _separate_trace_stores() -> AsyncIterator[tuple[ExecutionRepositoryImpl, StateStepArchive]]:
    group = InMemoryStateStorageGroup()
    core, evidence = InMemoryStateStore(group), InMemoryStateStore(group)
    await core.initialize()
    await evidence.initialize()
    repository = ExecutionRepositoryImpl(core, namespace="trace-owner", tenant_id="tenant")
    archive = ModelInteractionStateStepArchive(
        evidence, object_store=None, namespace="trace-owner", tenant_id="tenant",
        runtime_domain=PersistenceDomain.TRACE, execution_repository=repository,
    )
    await archive.initialize()
    try:
        execution = replace(_execution(), revision=1, producer_generation=1)
        await repository.create_execution(execution)
        yield repository, archive
    finally:
        await archive.close()
        await evidence.close()
        await core.close()


async def test_separate_trace_store_fences_against_core_producer_generation() -> None:
    async with _separate_trace_stores() as (repository, archive):
        run = AgentRunRecord("run")
        await archive.register_agent_run(run, execution_id="execution")
        before = await repository.get_observed("execution", tenant_id="tenant")
        event = StepEvent("run", "TOOL_CALL_STARTED", 1, tool_call_id="tool")
        await archive.sync_prepared_projection(
            run, events=(event,), checkpoints=(), execution_id="execution", producer_generation=1,
        )
        after = await repository.get_observed("execution", tenant_id="tenant")
        assert after.storage_revision == before.storage_revision + 1
        assert await archive.list_events(agent_run_id="run") == [event]
        current = await repository.get("execution", tenant_id="tenant")
        await repository.compare_and_swap("execution", tenant_id="tenant", expected_revision=current.revision,
                                          next_record=replace(current, revision=current.revision + 1, producer_generation=2))
        with pytest.raises(AIError) as stale:
            await archive.sync_prepared_projection(
                run, events=(replace(event, step_index=2),), checkpoints=(),
                execution_id="execution", producer_generation=1,
            )
        assert stale.value.code is ErrorCode.STORAGE_CONFLICT
        assert await archive.list_events(agent_run_id="run") == [event]


@pytest.mark.parametrize("committed", (False, True))
async def test_trace_and_execution_fence_share_rollback_and_unknown_commit(
    monkeypatch: pytest.MonkeyPatch, committed: bool,
) -> None:
    async with _separate_trace_stores() as (repository, archive):
        run = AgentRunRecord("run")
        await archive.register_agent_run(run, execution_id="execution")
        before = await repository.get_observed("execution", tenant_id="tenant")
        event = StepEvent("run", "TOOL_CALL_STARTED", 1, tool_call_id="tool")
        group = archive.state_store.storage_group
        mutate = group.mutate

        async def fail(stores, callback):
            async def operation(transaction):
                result = await callback(transaction)
                if not committed:
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                return result
            await mutate(stores, operation)
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})

        with monkeypatch.context() as patch:
            patch.setattr(group, "mutate", fail)
            with pytest.raises(AIError) as error:
                await archive.append_event(event, execution_id="execution")
            assert error.value.code is (
                ErrorCode.STORAGE_COMMIT_UNKNOWN if committed else ErrorCode.STORAGE_CONFLICT
            )
        after = await repository.get_observed("execution", tenant_id="tenant")
        assert after.storage_revision == before.storage_revision + int(committed)
        assert await archive.list_events(agent_run_id="run") == ([event] if committed else [])


async def test_trace_cannot_expand_an_existing_transaction_without_core_enlistment() -> None:
    async with _separate_trace_stores() as (repository, archive):
        before = await repository.get_observed("execution", tenant_id="tenant")

        async def incomplete(_transaction) -> None:
            await archive.register_agent_run(AgentRunRecord("run"), execution_id="execution")

        with pytest.raises(StateTransactionNestingError):
            await archive.state_store.mutate(incomplete)
        assert await archive.get_agent_run(agent_run_id="run") is None
        assert await repository.get_observed("execution", tenant_id="tenant") == before


@pytest.mark.parametrize("checkpoint_enabled", (False, True))
async def test_core_producer_fencing_does_not_require_trace_archive(checkpoint_enabled: bool) -> None:
    async with _separate_trace_stores() as (repository, unused_trace):
        store = RuntimeAgentRunStore(
            StagingAgentRunStore(),
            conversation_archive=InMemoryStepArchive(PersistenceDomain.CONVERSATION),
            execution_archive=None,
            execution_repository=repository, tenant_id="tenant",
        )
        store.bind_step_store(native_checkpoint().store)
        await store.initialize()
        try:
            store.bind_execution_producer(
                "run", execution_id="execution", producer_generation=1,
                conversation=False, restart_checkpoints=checkpoint_enabled, durable_trace=False,
            )
            await store.register_agent_run(AgentRunRecord("run"), execution_id="execution")
            current = await repository.get("execution", tenant_id="tenant")
            await repository.compare_and_swap("execution", tenant_id="tenant", expected_revision=current.revision,
                                              next_record=replace(current, revision=current.revision + 1, producer_generation=2))
            # Local staging is not a dispatch or persistence boundary.
            await store.save_checkpoint(
                AgentRunCheckpoint("run", 1, [ModelRequest(parts=[UserPromptPart("question")])]),
                execution_id="execution", producer_generation=1,
            )
            with pytest.raises(AIError) as stale:
                await store.require_active_producer("run")
            assert stale.value.code is ErrorCode.STORAGE_CONFLICT
            assert await store.read_store(PersistenceDomain.CHECKPOINT).latest_snapshot(
                run_id="run", include_interrupted=True,
            ) is None
        finally:
            await store.preflight_close()
            await store.close()


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
async def test_materialized_trace_partition_is_atomic_with_core_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    storage = Persistence(_storage(backend, tmp_path))
    await storage.initialize(namespace="trace-partition", tenant_id="tenant")
    storage.run_store.bind_step_store(native_checkpoint().store)
    try:
        repository = storage.execution.executions
        archive = storage.run_store.read_store(PersistenceDomain.TRACE)
        assert isinstance(archive, StateStepArchive)
        assert archive.state_store is not repository.state_store
        assert archive.state_store.storage_group is repository.state_store.storage_group
        execution = replace(_execution(), revision=1, producer_generation=1)
        await repository.create_execution(execution)
        run = AgentRunRecord("run")
        await archive.register_agent_run(run, execution_id="execution")
        event = StepEvent("run", "TOOL_CALL_STARTED", 1, tool_call_id="tool")
        before = await repository.get_observed("execution", tenant_id="tenant")
        group = archive.state_store.storage_group
        mutate = group.mutate

        async def rollback(stores, callback):
            async def fail(transaction):
                await callback(transaction)
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            return await mutate(stores, fail)

        with monkeypatch.context() as patch:
            patch.setattr(group, "mutate", rollback)
            with pytest.raises(AIError) as failure:
                await archive.append_event(event, execution_id="execution")
            assert failure.value.code is ErrorCode.STORAGE_CONFLICT
        assert await archive.list_events(agent_run_id="run") == []
        assert await repository.get_observed("execution", tenant_id="tenant") == before
        await archive.append_event(event, execution_id="execution")
        assert await archive.list_events(agent_run_id="run") == [event]
        assert (await repository.get_observed("execution", tenant_id="tenant")).storage_revision == before.storage_revision + 1
    finally:
        await storage.close()
