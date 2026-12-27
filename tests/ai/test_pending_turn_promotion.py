#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pending turns acquire durable producer authority before effects begin."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from sqlalchemy import event

from linktools.ai.persistence import Persistence
from linktools.ai.core import ExecutionEventType, ExecutionStatus, IdempotencyStatus, agent_run_id
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence.contracts import AgentAttemptClaim, ExecutionRecord, ExecutionRecoveryDetail, ExecutionRecoveryState, RuntimePayloadRef
from linktools.ai.persistence.state import active_state_scope
from linktools.ai.storage import StoredPayload

from .test_incremental_projection_boundaries import _storage
from .test_pending_turn_commit import (
    _NAMESPACE,
    _PendingTurn,
    _TurnState,
    _pending_turn as _session_pending_turn,
    _snapshot,
    _turn_state,
)
from .test_runtime_storage_contracts import _runtime_commands
from .test_session_admission import _session

pytestmark = pytest.mark.asyncio


def _context() -> RuntimePayloadRef:
    return RuntimePayloadRef(StoredPayload.inline_json({"prepared": True}), None)


@asynccontextmanager
async def _promotion_state(backend: str, path: Path):
    if backend == "memory":
        async with _turn_state(backend, path) as state:
            yield state
        return
    async with Persistence.open(_NAMESPACE, storage=_storage(backend, path), tenant_id="tenant") as storage:
        # Only supplies fixture timestamps; the independent SQL request never
        # attaches to a Session record or writes old ConversationState.
        state = _TurnState(storage, _runtime_commands(storage, _NAMESPACE), _session())
        # Bootstrap lazy archive identity before arming promotion-only transaction probes.
        await storage.execution.executions.prepare_content(_pending_turn(state).reservation.execution)
        yield state


def _pending_turn(state: _TurnState, **options) -> _PendingTurn:
    turn = _session_pending_turn(state, **options)
    if state.storage.conversation.sessions is not None:
        return turn
    execution = replace(turn.reservation.execution, session_id=None, conversation_agent_run_id=None, conversation=False)
    return replace(turn, reservation=replace(turn.reservation, execution=execution))


def _source_group(state: _TurnState):
    return state.storage.execution.executions.state_store.storage_group


async def _promote(
    state: _TurnState, turn: _PendingTurn, context: RuntimePayloadRef | None,
) -> ExecutionRecord:
    return await state.commands.pending_commands.promote_pending_turn(
        turn.reservation,
        expected_session=state.session if state.storage.conversation.sessions is not None else None,
        captured_input_context=context,
    )


async def _assert_promoted(
    state: _TurnState, turn: _PendingTurn, context: RuntimePayloadRef | None,
    result: ExecutionRecord,
) -> None:
    execution = result
    initial = turn.reservation.execution
    prepared = context is not None
    assert execution == replace(
        initial, status=ExecutionStatus.STARTED, revision=3 if prepared else 1,
        event_seq=1, agent_run_seq=1 if prepared else 0, input_context=context,
        started_at=initial.created_at, updated_at=execution.updated_at,
        producer_generation=2 if prepared else 0, producer_claim_id=execution.producer_claim_id,
        recovery=ExecutionRecoveryDetail(agent_run_id=agent_run_id(namespace=_NAMESPACE, tenant_id="tenant",
                   execution_id=initial.execution_id, agent_run_seq=1) if prepared else None),
    )
    storage = state.storage
    assert await storage.execution.executions.get(initial.execution_id, tenant_id="tenant") == execution
    identity = turn.reservation.idempotency
    assert await storage.execution.idempotency.get(identity.scope, identity.idempotency_key, tenant_id="tenant") == replace(
        identity, status=IdempotencyStatus.STARTED,
    )
    head = await storage.execution.executions.get(initial.execution_id, tenant_id="tenant")
    assert head is not None and (head.status not in {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED} and head.history_seal_digest is None)
    assert execution.producer_generation == (2 if prepared else 0)
    assert bool(execution.producer_claim_id) is prepared
    sessions = storage.conversation.sessions
    if sessions is not None:
        assert await sessions.get(state.session.session_id, tenant_id="tenant") == replace(
            state.session, active_execution_id=initial.execution_id,
        )
        assert await sessions.timeline_head(state.session.session_id, tenant_id="tenant") == 1
        timeline = await sessions.list_timeline_turns(
            state.session.session_id, tenant_id="tenant", start_turn_seq=1, end_turn_seq=2,
        )
        assert [item.execution_id for item in timeline] == [initial.execution_id]
        assert not await sessions.list_timeline_commits(
            state.session.session_id, tenant_id="tenant", start_turn_seq=1, end_turn_seq=2,
        )
    else:
        assert execution.session_id is None and execution.conversation_agent_run_id is None
    events = (await storage.execution.events.list(initial.execution_id, tenant_id="tenant", after_event_seq=0, limit=20)).items
    assert [(item.event_seq, item.event_type, item.payload) for item in events] == [(1, ExecutionEventType.EXECUTION_STARTED, {})]
    archive = storage.run_store.read_store(PersistenceDomain.CONVERSATION)
    assert await archive.checkpoint_count(agent_run_id=turn.run.agent_run_id) == 0
    if sessions is not None:
        assert [item async for item in archive.iter_session_messages("history", tenant_id="tenant")] == []
    else:
        assert await storage.conversation.histories.get("history", tenant_id="tenant") is None


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("prepared", (False, True))
async def test_pending_turn_promotion_commits_one_boundary_and_can_prepare_after_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, prepared: bool,
) -> None:
    async with _promotion_state(backend, tmp_path) as state:
        turn = _pending_turn(state)
        context = _context() if prepared else None
        group = _source_group(state)
        original = type(group).mutate
        boundaries = []
        transactions = set()

        async def count_boundaries(self, stores, callback):
            if self is group and active_state_scope() is None:
                boundaries.append(True)
            return await original(self, stores, callback)

        def capture(connection, _cursor, statement, _parameters, _context, _many):
            if statement.split()[0].upper() in {"INSERT", "UPDATE", "DELETE"}:
                transactions.add(connection.get_transaction())

        engine = group.context.engine.sync_engine if backend == "sqlite" else None
        with monkeypatch.context() as patch:
            patch.setattr(type(group), "mutate", count_boundaries)
            if engine is not None:
                event.listen(engine, "before_cursor_execute", capture)
            try:
                result = await _promote(state, turn, context)
            finally:
                if engine is not None:
                    event.remove(engine, "before_cursor_execute", capture)
        assert boundaries == [True]
        if engine is not None:
            assert len(transactions) == 1 and None not in transactions
        await _assert_promoted(state, turn, context, result)
        if not prepared:
            execution = result
            context = _context()
            activated = await state.commands.start_commands.commit_prepared_agent_attempt_checkpoint(
                AgentAttemptClaim(execution.execution_id, execution.revision, execution.agent_run_seq,
                                  execution.recovery_state), context,
            )
            activated = activated.value
            await _assert_promoted(state, turn, context, activated)


@pytest.mark.parametrize(("backend", "conflict"), (
    ("memory", "existing_request"), ("sqlite", "existing_request"), ("memory", "stale_session"),
))
async def test_pending_turn_promotion_rejects_existing_request_or_changed_session_without_writes(
    tmp_path: Path, backend: str, conflict: str,
) -> None:
    async with _promotion_state(backend, tmp_path) as state:
        turn = _pending_turn(state)
        if conflict == "existing_request":
            existing = _pending_turn(state, execution_id="preexisting")
            reserved = await state.storage.execution.executions.reserve_start(existing.reservation)
            assert reserved.created
        else:
            await state.storage.conversation.sessions.compare_and_swap(
                state.session.session_id, tenant_id="tenant", expected_revision=state.session.revision,
                next_record=replace(state.session, revision=state.session.revision + 1, metadata={"changed": True}),
            )
        before = await _snapshot(state)
        with pytest.raises(AIError) as raised:
            await _promote(state, turn, _context())
        assert raised.value.code is (ErrorCode.STORAGE_CONFLICT if conflict == "existing_request" else ErrorCode.SESSION_BUSY)
        assert await _snapshot(state) == before


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("prepared", (False, True))
async def test_pending_turn_promotion_last_stage_failure_rolls_back_all_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, prepared: bool,
) -> None:
    async with _promotion_state(backend, tmp_path) as state:
        turn = _pending_turn(state)
        context = _context() if prepared else None
        group = _source_group(state)
        original = type(group).mutate
        before = await _snapshot(state)
        staged = []

        async def fail_before_commit(self, stores, callback):
            outer = self is group and active_state_scope() is None
            async def guarded(transaction):
                result = await callback(transaction)
                if outer:
                    staged.append(result)
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                return result
            return await original(self, stores, guarded)

        with monkeypatch.context() as patch:
            patch.setattr(type(group), "mutate", fail_before_commit)
            with pytest.raises(AIError) as raised:
                await _promote(state, turn, context)
        assert raised.value.code is ErrorCode.STORAGE_CONFLICT and len(staged) == 1
        assert staged[0].revision == (3 if prepared else 1)
        assert staged[0].recovery_state is (ExecutionRecoveryState.ACTIVE if prepared else ExecutionRecoveryState.ADMITTED)
        assert await _snapshot(state) == before
        await _assert_promoted(state, turn, context, await _promote(state, turn, context))


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("prepared", (False, True))
@pytest.mark.parametrize("readback_available", (False, True))
async def test_pending_turn_promotion_lost_ack_requires_committed_readback_for_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, prepared: bool, readback_available: bool,
) -> None:
    async with _promotion_state(backend, tmp_path) as state:
        turn = _pending_turn(state)
        context = _context() if prepared else None
        group = _source_group(state)
        mutate, read_many = type(group).mutate, type(group).read_many
        committed = []
        authorized = []

        async def lose_ack(self, stores, callback):
            outer = self is group and active_state_scope() is None
            result = await mutate(self, stores, callback)
            if outer:
                committed.append(result)
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
            return result

        async def unavailable_read(self, stores, callback):
            if self is group and committed and not readback_available:
                raise OSError("promotion committed but cannot be confirmed")
            return await read_many(self, stores, callback)

        with monkeypatch.context() as patch:
            patch.setattr(type(group), "mutate", lose_ack)
            patch.setattr(type(group), "read_many", unavailable_read)
            if readback_available:
                authorized.append(await _promote(state, turn, context))
            else:
                with pytest.raises(AIError) as raised:
                    authorized.append(await _promote(state, turn, context))
                assert raised.value.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
        assert len(committed) == 1
        assert authorized == (committed if readback_available else [])
        await _assert_promoted(state, turn, context, committed[0])
        before = await _snapshot(state)
        with pytest.raises(AIError) as replay:
            await _promote(state, turn, context)
        assert replay.value.code is (ErrorCode.SESSION_BUSY if backend == "memory" else ErrorCode.STORAGE_CONFLICT)
        assert await _snapshot(state) == before


@pytest.mark.parametrize("prepared", (False, True))
async def test_pending_turn_promotion_independent_connections_grant_only_one_candidate_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared: bool,
) -> None:
    async with _promotion_state("sqlite", tmp_path) as first:
        second_storage = Persistence(_storage("sqlite", tmp_path))
        await second_storage.initialize(namespace=_NAMESPACE, tenant_id="tenant")
        try:
            second = _TurnState(second_storage, _runtime_commands(second_storage, _NAMESPACE), first.session)
            turns = (_pending_turn(first, execution_id="first"), _pending_turn(second, execution_id="second"))
            context = _context() if prepared else None
            groups = tuple(_source_group(state) for state in (first, second))
            assert groups[0] is not groups[1] and groups[0].context.engine is not groups[1].context.engine
            original = type(groups[0]).mutate
            ready = asyncio.Event()
            entered = set()

            async def simultaneous_mutation(self, stores, callback):
                if self in groups and active_state_scope() is None and self not in entered:
                    entered.add(self)
                    if len(entered) == 2:
                        ready.set()
                    await asyncio.wait_for(ready.wait(), 5)
                return await original(self, stores, callback)

            with monkeypatch.context() as patch:
                patch.setattr(type(groups[0]), "mutate", simultaneous_mutation)
                results = await asyncio.wait_for(asyncio.gather(
                    _promote(first, turns[0], context), _promote(second, turns[1], context),
                    return_exceptions=True,
                ), 15)
            assert len(entered) == 2
            successful = [item for item in results if isinstance(item, ExecutionRecord)]
            errors = [item for item in results if isinstance(item, BaseException)]
            assert len(successful) == len(errors) == 1, results
            assert isinstance(errors[0], AIError) and errors[0].code is ErrorCode.STORAGE_CONFLICT
            winner = successful[0]
            winning_turn = next(turn for turn in turns if turn.reservation.execution.execution_id == winner.execution_id)
            await _assert_promoted(first, winning_turn, context, winner)
            losing_id = next(turn.reservation.execution.execution_id for turn in turns if turn is not winning_turn)
            assert await first.storage.execution.executions.get(losing_id, tenant_id="tenant") is None
            assert await second.storage.execution.executions.get(losing_id, tenant_id="tenant") is None
            assert not (await first.storage.execution.events.list(losing_id, tenant_id="tenant", after_event_seq=0, limit=20)).items
        finally:
            await second_storage.close()
