#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trace checkpoint materialization keeps replay and optimistic ownership checks."""

from linktools.ai.persistence import Persistence
import asyncio
import getpass
from pathlib import Path

import pytest
from sqlalchemy import event
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.persistence._sql_transaction import _SqlTransaction
from linktools.ai.persistence._step_contracts import AgentRunCheckpoint, AgentRunRecord
from linktools.ai.persistence.state import FactQuery, StoredFact, StoredRecord
from .test_checkpoint_metadata_snapshot_io import _trace_archive


@pytest.mark.asyncio
async def test_checkpoint_materialization_skips_fresh_fact_read_and_verifies_replay(
    tmp_path: Path,
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'state.db'}")
    await provision_database(engine)
    state = Persistence(PersistenceStorage.sql(engine))
    await state.initialize(namespace="checkpoint-io", tenant_id="tenant")
    archive = await _trace_archive(state)
    run = AgentRunRecord("run")
    checkpoint = AgentRunCheckpoint("run", 1, [], transcript_message_count_before=0)
    statements: list[str] = []

    def capture_sql(
        _connection: object, _cursor: object, statement: str,
        _parameters: object, _context: object, _executemany: bool,
    ) -> None:
        if statement.startswith("SELECT") and "ORDER BY ai_state_facts.sequence DESC" in statement:
            statements.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        await archive.materialize_checkpoint(run, checkpoint, execution_id="execution")
        assert len(statements) == 0
        statements.clear()
        await archive.materialize_checkpoint(run, checkpoint, execution_id="execution")
        assert len(statements) == 1
        assert await archive.checkpoint_count(agent_run_id="run") == 1
        latest = await archive.latest_checkpoint(agent_run_id="run")
        assert latest is not None and latest.messages == [] and latest.step_index == 1
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)
        await state.close()
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("_server", ("postgresql",), indirect=True)
async def test_checkpoint_publication_fences_concurrent_execution_writers(
    _server: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, command = _server
    engine = create_async_engine(URL.create(
        "postgresql+asyncpg", username=getpass.getuser(), database=command[-1],
        query={"host": command[command.index("-h") + 1]},
    ), isolation_level="READ COMMITTED")
    await provision_database(engine)
    state = Persistence(PersistenceStorage.sql(engine))
    await state.initialize(namespace="checkpoint-race", tenant_id="tenant")
    archive = await _trace_archive(state)
    run = AgentRunRecord("run")
    checkpoint = AgentRunCheckpoint("run", 1, [], transcript_message_count_before=0)
    await archive.register_agent_run(run, execution_id="execution")
    observed = asyncio.Event()
    competing = asyncio.Event()
    release = asyncio.Event()
    original = _SqlTransaction.list_facts
    original_guard = _SqlTransaction.guard_record
    first: asyncio.Task[None] | None = None
    second: asyncio.Task[None] | None = None

    async def pause_after_absent_fact(
        transaction: _SqlTransaction, query: FactQuery,
    ) -> tuple[StoredFact, ...]:
        result = await original(transaction, query)
        if asyncio.current_task() is first and query.latest and not observed.is_set():
            assert not result
            observed.set()
            await release.wait()
        return result

    async def observe_competing_guard(
        transaction: _SqlTransaction, key: bytes, *, expected_storage_revision: int,
    ) -> StoredRecord | None:
        if asyncio.current_task() is second:
            competing.set()
        return await original_guard(
            transaction, key, expected_storage_revision=expected_storage_revision,
        )

    monkeypatch.setattr(_SqlTransaction, "list_facts", pause_after_absent_fact)
    monkeypatch.setattr(_SqlTransaction, "guard_record", observe_competing_guard)
    try:
        first = asyncio.create_task(archive.materialize_checkpoint(run, checkpoint, execution_id="execution"))
        await asyncio.wait_for(observed.wait(), 5)
        second = asyncio.create_task(archive.materialize_checkpoint(run, checkpoint, execution_id="execution"))
        await asyncio.wait_for(competing.wait(), 5)
        # The first writer already holds the execution CAS row lock. Let it
        # commit before awaiting the competing writer's stale-revision conflict.
        release.set()
        await asyncio.wait_for(first, 5)
        with pytest.raises(AIError) as raised:
            await asyncio.wait_for(second, 5)
        assert raised.value.code is ErrorCode.STORAGE_CONFLICT
        await archive.materialize_checkpoint(run, checkpoint, execution_id="execution")
        assert await archive.checkpoint_count(agent_run_id="run") == 1
        latest = await archive.latest_checkpoint(agent_run_id="run")
        assert latest is not None and latest.messages == [] and latest.step_index == 1
    finally:
        release.set()
        tasks = [task for task in (first, second) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await state.close()
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", (False, True))
async def test_trace_preparation_bounds_metadata_read_transactions(tmp_path: Path, replay: bool) -> None:
    state = Persistence(PersistenceStorage.sqlite(tmp_path / "preparation.db"))
    await state.initialize(namespace="checkpoint-preparation", tenant_id="tenant")
    archive = await _trace_archive(state)
    run = AgentRunRecord("run")
    checkpoint = AgentRunCheckpoint("run", 1, [], transcript_message_count_before=0)
    engine = archive.state_store.storage_group.context.engine.sync_engine
    begins = []

    def begin(connection):
        begins.append(connection)

    try:
        if replay:
            await archive.materialize_checkpoint(run, checkpoint, execution_id="execution")
        event.listen(engine, "begin", begin)
        try:
            batch = await archive.prepare_checkpoints(run, (checkpoint,))
            prepared, = batch.checkpoints
        finally:
            event.remove(engine, "begin", begin)
        assert prepared.stored.step_index == checkpoint.step_index
        assert batch.target_transcript_message_count == 0
        assert len(begins) <= 3
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
async def test_trace_metadata_cancellation_releases_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    from linktools.ai.persistence.state import active_state_scope
    from .test_incremental_projection_boundaries import _storage

    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="checkpoint-cancel", tenant_id="tenant")
    archive = await _trace_archive(state)
    run = AgentRunRecord("run")
    checkpoint = AgentRunCheckpoint("run", 1, [], transcript_message_count_before=0)
    read = archive.state_store.read

    async def cancelled_read(callback):
        async def cancel(transaction):
            assert active_state_scope() is not None
            raise asyncio.CancelledError
        return await read(cancel)

    try:
        monkeypatch.setattr(archive.state_store, "read", cancelled_read)
        with pytest.raises(asyncio.CancelledError):
            await archive.prepare_checkpoints(run, (checkpoint,))
        assert active_state_scope() is None
        monkeypatch.setattr(archive.state_store, "read", read)
        batch = await archive.prepare_checkpoints(run, (checkpoint,))
        assert batch.checkpoints[0].stored.step_index == 1
    finally:
        await state.close()
