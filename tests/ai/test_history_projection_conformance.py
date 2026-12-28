#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execution history projection for claimed and materialized attempts."""

from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
from linktools.ai.persistence import Persistence
import asyncio
import hashlib
import json
import zlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from linktools.ai.agent import AgentBindingContract
from linktools.ai.agent._output import bind_output
from linktools.ai.core import (
    ExecutionLineageKind,
    ExecutionStatus,
    HmacCursorSigner,
    Principal,
    TenantAuthorizationPolicy,
    agent_conversation_id as make_agent_conversation_id,
    agent_run_id as make_agent_run_id,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.history import History
from linktools.ai.persistence import NativeMessageRoot, PersistenceStorage
from linktools.ai.history._projection import StepExecutionHistoryReader
from linktools.ai.history._service import DefaultExecutionHistoryService
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence._domain_codec import _encode_persisted_domain
from linktools.ai.persistence.codec import encode_envelope
from linktools.ai.persistence.contracts import ConversationHistoryRecord, ExecutionHistorySealRecord, ExecutionRecord, ExecutionRunSealHead, RuntimePayloadRef, TranscriptChunk, TranscriptMessageRef
from linktools.ai.persistence.runs import ExecutionTerminalSealPlan, StateStepArchive
from linktools.ai.persistence._model_interaction_store import ModelInteractionStateStepArchive
from linktools.ai.persistence.state import (
    StateLockOrderError,
    StoredFact,
    StateTransactionNestingError,
)
from linktools.ai.persistence.runs import LockOrderError
from linktools.ai.persistence._step_archive_lock import _AgentRunHistoryLock
from linktools.ai.spec import AgentSpec
from linktools.ai.storage import FilesystemObjectStore, ObjectRef, StoredPayload
from ._runtime_test_helpers import execution_owner_fields
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    UserPromptPart,
)
from linktools.ai.persistence._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
    StepEvent,
)
from sqlalchemy.ext.asyncio import create_async_engine
from linktools.ai.persistence._archive import ArchiveRoot, ContentArchive, ContentRecord
from linktools.ai.persistence._archive_closure import validate_native_message_content
from linktools.ai.persistence._step_message_content import NativeMessageContent
from linktools.ai.persistence._step_schema import build_step_sql_metadata
from linktools.ai.persistence._sql import SqlStateStore
from linktools.ai.persistence._payload import decode_payload_bytes


async def _message_content_records(
    contents: ContentArchive, roots: Sequence[ArchiveRoot | NativeMessageRoot],
) -> tuple[ContentRecord, ...]:
    """Inspect selected stored bodies without warming the payload read path."""
    records = []
    for root in roots:
        if isinstance(root, NativeMessageRoot):
            assert isinstance(contents.store, SqlStateStore)
            assert root.group_id == contents.scope_id
            context = contents.store.context
            observer = NativeMessageContent(
                context, store_key=root.store_key, group_id=root.group_id,
            )
            query = observer.range_query((root,))
            if query is None:
                continue
            async with context.sessions() as session, session.begin():
                rows = (await session.execute(query.statement)).mappings().all()
            records.extend(validate_native_message_content(
                {**row, "store_key": root.store_key, "sha256": row["message_sha256"]},
                group_id=root.group_id,
            ) for row in rows if row["raw_size"] is not None)
        else:
            identities = await contents.content_ids(root)
            records.extend(await contents.content_records(identities))
    return tuple(records)


def _binding() -> AgentBindingContract:
    output = bind_output()
    return AgentBindingContract(
        agent_spec=AgentSpec("default", model="default", tool_retries=3, output_retries=3),
        model_contract={"route_id": "default", "model_identity": "test:model"},
        selected=(),
        subagents=(),
        output_mode=output.mode,
        output_schema=output.schema_definition,
    )


def _record(status: ExecutionStatus, sequence: int) -> ExecutionRecord:
    now = datetime.now(timezone.utc)
    return ExecutionRecord(
        durable_trace=True,
        execution_id="execution",
        session_id=None,
        parent_execution_id=None,
        root_execution_id="execution",
        previous_execution_id=None,
        fork_base_execution_id=None,
        lineage_kind=ExecutionLineageKind.RUN,
        status=status,
        revision=0,
        event_seq=0,
        agent_run_seq=sequence,
        error_code=None,
        safe_error_details={},
        created_at=now,
        updated_at=now,
        mode="run",
        planning=False,
        thinking=False,
        binding=_binding(),
        **execution_owner_fields(),
    )




@pytest.mark.asyncio
async def test_history_head_requires_open_for_mutations() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="history-head", tenant_id="tenant")
    repository = state.execution.executions
    store = repository.state_store
    try:
        await repository.create_execution(_record(ExecutionStatus.STARTED, 1))
        head = await repository.get("execution", tenant_id="tenant")
        assert head is not None
        assert (head.status not in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED} and head.history_seal_digest is None)
        assert head.revision == 0
        assert head.history_seal_digest is None

        seal_record = ExecutionHistorySealRecord("execution", (), 0)

        async def require_open(transaction: object) -> None:
            await repository.require_execution_history_write_in_transaction(transaction, "execution")
            execution = await repository.get_in_transaction(transaction, "execution", tenant_id="tenant")
            assert execution is not None
            await repository.put_history_seal_in_transaction(transaction, seal_record)
            await repository.compare_and_swap_in_transaction(
                transaction, "execution", tenant_id="tenant", expected_revision=execution.revision,
                next_record=replace(execution, revision=execution.revision + 1,
                                    status=ExecutionStatus.SUCCEEDED, history_seal_digest=seal_record.seal_digest),
            )

        await store.mutate(require_open)
        head = await repository.get("execution", tenant_id="tenant")
        assert head is not None
        assert (head.history_seal_digest is not None)
        assert head.history_seal_digest == seal_record.seal_digest

        async def mutate_sealed(transaction: object) -> None:
            await repository.require_execution_history_write_in_transaction(
                transaction,
                "execution",
            )

        with pytest.raises(AIError) as raised:
            await store.mutate(mutate_sealed)
        assert raised.value.code is ErrorCode.STORAGE_CONFLICT
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_execution_projection_paths_reject_a_sealed_history_head(
    tmp_path: Path,
) -> None:
    state = Persistence(PersistenceStorage.from_root(tmp_path / "runtime",exclusive_writer=True))
    await state.initialize(namespace="history-fence", tenant_id="tenant")
    try:
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 1))
        await _materialize_attempt(state, 1, "before-seal")
        repository = state.execution.executions
        open_head = await repository.get("execution", tenant_id="tenant")
        assert open_head is not None
        assert (open_head.status not in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED} and open_head.history_seal_digest is None)
        assert open_head.revision == 0

        async def seal(transaction: object) -> None:
            await repository.require_execution_history_write_in_transaction(transaction, "execution")
            execution = await repository.get_in_transaction(transaction, "execution", tenant_id="tenant")
            assert execution is not None
            seal_record = await repository.get_history_seal("execution", tenant_id="tenant")
            await repository.put_history_seal_in_transaction(transaction, seal_record)
            await repository.compare_and_swap_in_transaction(
                transaction, "execution", tenant_id="tenant", expected_revision=execution.revision,
                next_record=replace(execution, revision=execution.revision + 1,
                                    status=ExecutionStatus.SUCCEEDED, history_seal_digest=seal_record.seal_digest),
            )

        await repository.state_store.mutate(seal)
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        assert isinstance(archive, StateStepArchive)
        agent_run_id = make_agent_run_id(
            namespace="history",
            tenant_id="tenant",
            execution_id="execution",
            agent_run_seq=1,
        )
        run = await archive.get_agent_run(agent_run_id=agent_run_id)
        assert run is not None
        before_events = await archive.list_events(agent_run_id=agent_run_id)
        before_head = await repository.get("execution", tenant_id="tenant")
        assert before_head is not None
        now = datetime.now(timezone.utc)

        with pytest.raises(AIError) as sync_error:
            await archive.sync_projection(
                run,
                events=(
                    StepEvent(
                        agent_run_id=agent_run_id,
                        event_type="AGENT_RUN_SUCCEEDED",
                        step_index=3,
                        timestamp=now,
                        agent_conversation_id=run.agent_conversation_id,
                        agent_id=run.agent_id,
                    ),
                ),
                checkpoints=(),
                execution_id="execution",
            )
        assert sync_error.value.code is ErrorCode.STORAGE_CONFLICT

        with pytest.raises(AIError) as empty_sync_error:
            await archive.sync_projection(
                run,
                events=(),
                checkpoints=(),
                execution_id="execution",
            )
        assert empty_sync_error.value.code is ErrorCode.STORAGE_CONFLICT

        with pytest.raises(AIError) as checkpoint_error:
            await archive.materialize_checkpoint(
                run,
                AgentRunCheckpoint(
                    agent_run_id=agent_run_id,
                    step_index=4,
                    messages=[
                        ModelRequest(parts=[UserPromptPart(content="after-seal")])
                    ],
                    agent_conversation_id=run.agent_conversation_id,
                    parent_agent_run_id=run.parent_agent_run_id,
                    agent_id=run.agent_id,
                    timestamp=now,
                    transcript_message_count_before=0,
                ),
                execution_id="execution",
            )
        assert checkpoint_error.value.code is ErrorCode.STORAGE_CONFLICT
        assert await archive.list_events(agent_run_id=agent_run_id) == before_events
        assert (
            await repository.get("execution", tenant_id="tenant")
            == before_head
        )
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_terminal_prepare_accepts_an_unprojected_execution_run(
    tmp_path: Path,
) -> None:
    state = Persistence(PersistenceStorage.from_root(tmp_path / "runtime",exclusive_writer=True))
    await state.initialize(namespace="history-unprojected", tenant_id="tenant")
    terminal_plan = None
    try:
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 1))
        agent_run_id = make_agent_run_id(
            namespace="history-unprojected",
            tenant_id="tenant",
            execution_id="execution",
            agent_run_seq=1,
        )
        now = datetime.now(timezone.utc)
        await state.run_store.register_agent_run(
            AgentRunRecord(
                agent_run_id=agent_run_id,
                agent_conversation_id=make_agent_conversation_id(
                    namespace="history-unprojected",
                    tenant_id="tenant",
                    execution_id="execution",
                ),
                parent_agent_run_id=None,
                agent_id="default",
                metadata={"agent_run_seq": "1"},
                started_at=now,
            )
        )

        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        assert isinstance(archive, StateStepArchive)
        assert await archive.get_agent_run(agent_run_id=agent_run_id) is None
        terminal_plan = await state.run_store.prepare_execution_terminal_seal(
            execution_id="execution",
            agent_run_ids=(agent_run_id,),
            binding_digest="a" * 64,
        )

        projection = terminal_plan.projections[0]
        assert projection.events == ()
        assert projection.checkpoints == ()
        assert projection.target_event_offset == 0
        assert projection.target_checkpoint_offset == 0
        assert projection.target_transcript_message_count == 0
        assert projection.projection_digest == "empty"
    finally:
        if terminal_plan is not None:
            await state.run_store.discard_execution_terminal_seal(terminal_plan)
        await state.close()


@pytest.mark.asyncio
async def test_conversation_head_replacement_preserves_physical_identity(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runtime.db"
    provisioning_engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    await provision_database(provisioning_engine)
    await provisioning_engine.dispose()
    state = Persistence(PersistenceStorage.sqlite(
        path,
        object_store=FilesystemObjectStore(tmp_path / "objects"),
    ))
    await state.initialize(namespace="conversation-head", tenant_id="tenant")
    try:
        await state.conversation.histories.create(
            ConversationHistoryRecord(
                history_id="history",
                session_id="session",
                parent_history_id=None,
                prefix_index_head_id=None,
                inherited_message_count=0,
            )
        )
        now = datetime.now(timezone.utc)
        run = AgentRunRecord(
            agent_run_id="run",
            agent_conversation_id="conversation",
            parent_agent_run_id=None,
            agent_id="default",
            metadata={"history_id": "history"},
            started_at=now,
        )
        await state.run_store.read_store(PersistenceDomain.CONVERSATION).materialize_checkpoint(
            run,
            AgentRunCheckpoint(
                agent_run_id="run",
                step_index=1,
                messages=[ModelRequest(parts=[UserPromptPart(content="hello")])],
                agent_conversation_id="conversation",
                parent_agent_run_id=None,
                agent_id="default",
                timestamp=now,
                transcript_message_count_before=0,
            ),
        )
        head = await state.run_store.read_store(
            PersistenceDomain.CONVERSATION
        ).transcript_repository.get_head("history")
        assert head is not None
        assert head.message_count == 1
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_projection_flight_resolves_waiters_after_abandon() -> None:
    steps = Persistence(PersistenceStorage.in_memory())
    await steps.initialize(namespace="flight-abandon", tenant_id="tenant")
    try:
        store = steps.run_store
        captured = await store.capture_execution_projection("missing-run")
        assert captured is None
        await store.wait_projection_flight("missing-run")
    finally:
        await steps.close()


@pytest.mark.asyncio
async def test_terminal_commit_cancellation_still_finalizes_after_durable_commit() -> (
    None
):
    class Lifecycle:
        def __init__(self) -> None:
            self.finalized = asyncio.Event()

        async def finalize_execution_terminal_seal(self, plan: object) -> None:
            del plan
            self.finalized.set()

        async def discard_execution_terminal_seal(self, plan: object) -> None:
            del plan

        async def prepare_execution_terminal_seal(
            self, **kwargs: object
        ) -> ExecutionTerminalSealPlan:
            del kwargs
            return plan

    lifecycle = Lifecycle()
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=None, buffer=None, broker=None, events=None, tenant_id="tenant",
    )
    backend._execution_buffer = None
    backend._run_stores = {
        PersistenceDomain.TRACE: object.__new__(ModelInteractionStateStepArchive),
        PersistenceDomain.CONVERSATION: object(),
        PersistenceDomain.CHECKPOINT: object(),
    }
    backend._run_store = object()
    backend._agent_run_lifecycle = lifecycle
    backend._checkpoint_tasks = set()
    backend.publication.pending_events = {}
    backend.publication.pending_locks = {}
    backend._execution_durable_tasks = {}
    backend._metric_recorder = None
    backend._terminal_publication = None
    backend._namespace = "test"
    started = asyncio.Event()

    async def commit(*args: object, **kwargs: object) -> object:
        del args, kwargs
        started.set()
        await asyncio.sleep(0.01)
        return SimpleNamespace(execution=SimpleNamespace(event_seq=0))

    backend.terminal_checkpoints.commit_locked = commit
    current = _record(ExecutionStatus.SUCCEEDED, 0)
    plan = ExecutionTerminalSealPlan("execution", "a" * 64, (), ())
    task = asyncio.create_task(
        backend.terminal_checkpoints.commit(
            current,
            object(),
            agent_run_id=None,
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await lifecycle.finalized.wait()
    await asyncio.sleep(0)
    assert not backend._checkpoint_tasks


@pytest.mark.asyncio
async def test_run_history_lock_rejects_cross_run_nesting() -> None:
    history_lock = _AgentRunHistoryLock()

    async with history_lock.hold("run-a"):
        with pytest.raises(LockOrderError):
            async with history_lock.hold("run-b"):
                pass


@pytest.mark.asyncio
async def test_state_callback_cannot_acquire_run_history_lock() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="lock-order", tenant_id="tenant")
    history_lock = _AgentRunHistoryLock()
    try:

        async def callback(_transaction: object) -> None:
            async with history_lock.hold("run"):
                pass

        with pytest.raises(StateLockOrderError):
            await state.execution.executions.state_store.mutate(callback)
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_read_only_state_callback_rejects_mutation() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="read-only", tenant_id="tenant")
    try:

        async def callback(transaction: object) -> None:
            await transaction.next_sequence(b"x" * 32)

        with pytest.raises(StateTransactionNestingError):
            await state.execution.executions.state_store.read(callback)
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_read_only_state_callback_rejects_record_guard() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="read-only-guard", tenant_id="tenant")
    try:

        async def callback(transaction: object) -> None:
            await transaction.guard_record(
                b"x" * 32,
                expected_storage_revision=0,
            )

        with pytest.raises(StateTransactionNestingError):
            await state.execution.executions.state_store.read(callback)
    finally:
        await state.close()


async def _materialize_attempt(state: Persistence, sequence: int, prompt: str) -> None:
    repository = state.execution.executions
    if await repository.get("execution", tenant_id="tenant") is None:
        await repository.create_execution(_record(ExecutionStatus.STARTED, sequence))
    agent_run_id = make_agent_run_id(
        namespace="history",
        tenant_id="tenant",
        execution_id="execution",
        agent_run_seq=sequence,
    )
    agent_conversation_id = make_agent_conversation_id(
        namespace="history",
        tenant_id="tenant",
        execution_id="execution",
    )
    now = datetime.now(timezone.utc)
    await state.run_store.register_agent_run(
        AgentRunRecord(
            agent_run_id=agent_run_id,
            agent_conversation_id=agent_conversation_id,
            parent_agent_run_id=None,
            agent_id="default",
            metadata={
                "agent_run_seq": str(sequence),
                "agent_id": "default",
            },
            started_at=now,
        )
    )
    await state.run_store.append_event(
        StepEvent(
            agent_run_id=agent_run_id,
            event_type="MODEL_REQUEST_STARTED",
            step_index=1,
            timestamp=now,
            agent_conversation_id=agent_conversation_id,
            agent_id="default",
        )
    )
    await state.run_store.append_event(
        StepEvent(
            agent_run_id=agent_run_id,
            event_type="MODEL_REQUEST_SUCCEEDED",
            step_index=2,
            timestamp=now,
            agent_conversation_id=agent_conversation_id,
            agent_id="default",
            metadata={
                "linktools.ai.model_usage.input_tokens": "0",
                "linktools.ai.model_usage.output_tokens": "0",
                "linktools.ai.model_usage.cache_read_tokens": "0",
                "linktools.ai.model_usage.cache_write_tokens": "0",
            },
        )
    )
    await state.run_store.save_checkpoint(
        AgentRunCheckpoint(
            agent_run_id=agent_run_id,
            step_index=2,
            messages=[
                ModelRequest(
                    parts=[UserPromptPart(content=prompt)],
                    conversation_id=agent_conversation_id,
                ),
                ModelResponse(
                    parts=[
                        ThinkingPart(content="plan"),
                        TextPart(content="response"),
                    ],
                    conversation_id=agent_conversation_id,
                ),
            ],
            agent_conversation_id=agent_conversation_id,
            parent_agent_run_id=None,
            agent_id="default",
            timestamp=now,
            transcript_message_count_before=0,
        )
    )
    await state.run_store.flush_execution_projection(
        agent_run_id,
        execution_id="execution",
    )
    seal = ExecutionHistorySealRecord(
               execution_id="execution",
               run_heads=(
            ExecutionRunSealHead(
                agent_run_id,
                2,
                1,
                2,
                "projection",
            ),
        ),
               execution_event_high_water=0,
           )
    await state.execution.executions.state_store.mutate(
        lambda transaction: state.execution.executions.put_history_seal_in_transaction(
            transaction,
            seal,
        )
    )


async def _finish_attempt(state: Persistence, status: ExecutionStatus) -> None:
    repository = state.execution.executions
    execution = await repository.get("execution", tenant_id="tenant")
    seal = await repository.get_history_seal("execution", tenant_id="tenant")
    await repository.compare_and_swap(
        "execution", tenant_id="tenant", expected_revision=execution.revision,
        next_record=replace(execution, revision=execution.revision + 1, status=status,
                            history_seal_digest=seal.seal_digest),
    )


def _reader(state: Persistence) -> StepExecutionHistoryReader:
    return StepExecutionHistoryReader(
        namespace="history",
        executions=state.execution.executions,
        store=state.run_store.read_store(PersistenceDomain.TRACE),
        cursor_signer=HmacCursorSigner("history", b"history-key"),
    )


@pytest.mark.asyncio
async def test_in_memory_raw_refs_use_the_same_exact_contract_as_durable() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="history-in-memory-refs", tenant_id="tenant")
    try:
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 1))
        await _materialize_attempt(state, 1, "in-memory-ref")
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        agent_run_id = make_agent_run_id(
            namespace="history",
            tenant_id="tenant",
            execution_id="execution",
            agent_run_seq=1,
        )
        resolved = await archive.resolve_transcript_message_refs(
            (TranscriptMessageRef(PersistenceDomain.TRACE, agent_run_id, 0),)
        )
        assert len(resolved) == 1
        assert isinstance(resolved[0].message, ModelRequest)
        assert resolved[0].message.parts[0].content == "in-memory-ref"

        for ref in (
            TranscriptMessageRef(PersistenceDomain.TRACE, "missing-run", 0),
            TranscriptMessageRef(PersistenceDomain.TRACE, agent_run_id, 999),
        ):
            with pytest.raises(AIError) as raised:
                await archive.resolve_transcript_message_refs((ref,))
            assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_terminal_seal_reuses_durable_projection_after_staging_release(
    tmp_path: Path,
) -> None:
    state = Persistence(PersistenceStorage.from_root(tmp_path / "runtime",exclusive_writer=True))
    await state.initialize(namespace="history", tenant_id="tenant")
    try:
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 1))
        await _materialize_attempt(state, 1, "durable-only")
        await _finish_attempt(state, ExecutionStatus.SUCCEEDED)
        await state.retention.release_execution_handoff("execution", tenant_id="tenant")
        agent_run_id = make_agent_run_id(
            namespace="history",
            tenant_id="tenant",
            execution_id="execution",
            agent_run_seq=1,
        )
        terminal_plan = await state.run_store.prepare_execution_terminal_seal(
            execution_id="execution",
            agent_run_ids=(agent_run_id,),
            binding_digest="a" * 64,
        )
        assert terminal_plan.projections[0].projection_digest != "empty"
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        assert isinstance(archive, StateStepArchive)
        head = await archive.execution_history_head(agent_run_id)
        projection = terminal_plan.projections[0]
        assert head == (
            projection.target_event_offset,
            projection.target_checkpoint_offset,
            projection.target_transcript_message_count,
            projection.projection_digest,
        ), (head, projection)
        assert await archive.verify_execution_projection_head(
            terminal_plan.projections[0]
        )
        await state.run_store.finalize_execution_terminal_seal(terminal_plan)
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_failed_claimed_attempt_without_run_is_skipped() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="history", tenant_id="tenant")
    try:
        await state.execution.executions.create(_record(ExecutionStatus.FAILED, 1))
        reader = _reader(state)

        history = await reader.history(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )
        trace = await reader.trace(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )
        transcript = await reader.transcript(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )

        assert history.items == ()
        assert trace.items == ()
        assert transcript.items == ()
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_history_skips_missing_non_final_attempt() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="history", tenant_id="tenant")
    try:
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 2))
        await _materialize_attempt(state, 2, "attempt-2")
        await _finish_attempt(state, ExecutionStatus.FAILED)
        await state.retention.release_execution_handoff("execution", tenant_id="tenant")
        reader = _reader(state)

        history = await reader.history(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )
        trace = await reader.trace(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )
        transcript = await reader.transcript(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )

        assert [item.content for item in history.items] == [
            "attempt-2",
            "plan",
            "response",
        ]
        assert [item.payload["agent_run_seq"] for item in trace.items] == [2, 2]
        assert [item.text for item in transcript.items] == ["attempt-2", "response"]
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ("history", "trace", "transcript"))
async def test_successful_execution_requires_final_history_evidence(
    method_name: str,
) -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="history", tenant_id="tenant")
    try:
        await state.execution.executions.create(_record(ExecutionStatus.SUCCEEDED, 1))
        reader = _reader(state)
        method = getattr(reader, method_name)

        with pytest.raises(AIError) as error:
            await method("execution", tenant_id="tenant", cursor=None, limit=200)

        assert error.value.code is ErrorCode.EXECUTION_HISTORY_UNAVAILABLE
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_successful_history_preserves_user_prompt_and_projects_all_views() -> (
    None
):
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="history", tenant_id="tenant")
    try:
        prompt = '  {"question":"你好\\nworld","x":1}  '
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 1))
        await _materialize_attempt(state, 1, prompt)
        await _finish_attempt(state, ExecutionStatus.SUCCEEDED)
        await state.retention.release_execution_handoff("execution", tenant_id="tenant")
        reader = _reader(state)

        history = await reader.history(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )
        trace = await reader.trace(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )
        transcript = await reader.transcript(
            "execution", tenant_id="tenant", cursor=None, limit=200
        )

        assert [item.content for item in history.items] == [prompt, "plan", "response"]
        assert [item.payload["agent_run_seq"] for item in trace.items] == [1, 1]
        assert [item.text for item in transcript.items] == [prompt, "response"]
        assert [item.message_seq for item in history.items] == [1, 2, 2]
        assert [item.part_index for item in history.items] == [0, 0, 1]
        assert [item.message_seq for item in transcript.items] == [1, 2]
        assert [item.step_event_seq for item in trace.items] == [1, 2]
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("corruption", ("none", "raw-digest", "raw-size", "zlib", "truncated-zlib", "non-binary", "unknown-codec"))
async def test_public_transcript_rejects_corrupt_chunk_content(
    backend: str,
    corruption: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = (PersistenceStorage.in_memory() if backend == "memory" else
               PersistenceStorage(PersistenceStorage.from_root(
                   tmp_path / "state", exclusive_writer=True,
               ).plan, object_store=FilesystemObjectStore(tmp_path / "objects")))
    state = Persistence(storage)
    await state.initialize(namespace="history", tenant_id="tenant")
    try:
        objects = state.archive_object_store(PersistenceDomain.TRACE)
        await state.execution.executions.create(_record(ExecutionStatus.STARTED, 1))
        await _materialize_attempt(state, 1, "hello")
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        repository = archive.transcript_repository
        owner_id = make_agent_run_id(
            namespace="history", tenant_id="tenant", execution_id="execution", agent_run_seq=1,
        )
        chunk = await repository.latest_chunk(owner_id)
        assert chunk is not None
        contents = await repository.content_archive()
        content = (await _message_content_records(contents, (chunk.content,)))[0]
        identity = content.identity
        raw = decode_payload_bytes(content.body, codec=content.compression,
                                   raw_size=content.raw_size)
        compressed = zlib.compress(raw)
        if corruption == "zlib":
            compressed = b"not a zlib stream"
        elif corruption == "truncated-zlib":
            compressed = compressed[:-1]
        metadata = {**content.to_json(), "compression": "zlib"}
        if corruption == "unknown-codec":
            metadata["compression"] = "unknown-compression"
        elif corruption == "raw-digest":
            metadata["raw_digest"] = "0" * 64
        elif corruption == "raw-size":
            metadata["raw_size"] += 1
        elif corruption == "non-binary":
            metadata["payload"] = StoredPayload.inline_text("not a binary content body").to_json()
        content_key = contents._key("archive_content", identity)

        async def corrupt_content(transaction):
            stored = await transaction.get_record(content_key)
            assert stored is not None
            assert await transaction.replace_record(
                replace(stored, data=metadata, payload_bytes=compressed, storage_revision=stored.storage_revision + 1),
                expected_storage_revision=stored.storage_revision,
            )

        if isinstance(chunk.content, NativeMessageRoot):
            table = build_step_sql_metadata().tables["ai_messages"]
            async with contents.store.context.sessions() as sql, sql.begin():
                result = await sql.execute(table.update().where(
                    table.c.store_key == chunk.content.store_key,
                    table.c.sha256 == content.raw_digest,
                ).values(message=compressed, compression=metadata["compression"], raw_size=metadata["raw_size"],
                         sha256=metadata["raw_digest"],
                         payload_json=None if metadata["payload"] is None else json.dumps(metadata["payload"])))
                assert result.rowcount == 1
        else:
            await contents.store.mutate(corrupt_content)
        history = History(
            DefaultExecutionHistoryService(
                state.execution.executions, TenantAuthorizationPolicy("tenant"), _reader(state),
            ),
            tenant_id="tenant",
        )
        request = history.transcript(
            "execution", principal=Principal("caller", "tenant", "service"), include_content=True,
        )
        if corruption == "none":
            page = await request
            assert any(item.text == "hello" for item in page.items)
            assert any(item.text == "response" for item in page.items)
        else:
            with pytest.raises(AIError) as raised:
                await request
            assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
            if corruption == "zlib":
                assert isinstance(raised.value.__cause__, zlib.error)
            elif backend == "sqlite" and corruption in {"raw-digest", "unknown-codec"}:
                assert isinstance(raised.value.__cause__, ValueError)
    finally:
        await state.close()
