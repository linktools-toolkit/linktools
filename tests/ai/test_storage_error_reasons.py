#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public safe details distinguish stored-data failures without exposing content."""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic_ai_harness.step_persistence import ContinuableSnapshot
from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.persistence._session_turn_sql import SessionTurnKey
from linktools.ai.storage import FilesystemObjectStore, SqlObjectStore, build_object_sql_metadata

from .test_session_turn_sql import _TRANSCRIPT, accept


@pytest.mark.asyncio
async def test_session_history_reports_corrupt_terminal_charge(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'secret-sessions.db'}")
    key = SessionTurnKey("chat", "turn")
    try:
        await provision_database(engine)
        async with Persistence.open("test", storage=PersistenceStorage.sql(engine), tenant_id="a") as state:
            turns = state.session_turns
            assert turns is not None
            await turns.create("chat", config={})
            assert await accept(turns, "turn")
            assert await turns.finish(key, generation=1, turn_no=1, state="succeeded", transcript=_TRANSCRIPT)
            fetched = await turns.get_turn(key)
            assert fetched is not None
            async with engine.begin() as connection:
                await connection.execute(
                    turns._turns.update().values(
                        result_json={**fetched["result_json"], "terminal_text_bytes": 100_000},
                    ),
                )
            with pytest.raises(AIError) as raised:
                await turns.get_history_turn(key, lineage=())
            error = raised.value.to_safe_error(operation_id="test")
            assert error.code == ErrorCode.STORAGE_INTEGRITY_ERROR.value
            assert error.safe_details == {"phase": "session_history", "reason": "terminal_text_charge_mismatch"}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_step_takeover_reports_invalid_snapshot_descriptor(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'secret-checkpoint.db'}")
    steps = SqlStepStore(engine, namespace="test", tenant_id="a")
    try:
        await steps.initialize(local=True)
        await steps.save_snapshot(ContinuableSnapshot(
            run_id="run", conversation_id="chat", step_index=0, messages=[], idempotency_key="takeover",
        ))
        async with engine.begin() as connection:
            await connection.execute(text("UPDATE ai_step_snapshots SET messages = :descriptor"), {"descriptor": "{}"})
        async with steps._context.sessions() as session:
            with pytest.raises(AIError) as raised:
                await steps.capture_turn_checkpoint(session, run_id="run", conversation_id="chat")
        error = raised.value.to_safe_error(operation_id="test")
        assert error.code == ErrorCode.STORAGE_INTEGRITY_ERROR.value
        assert error.safe_details == {"phase": "step_recovery", "reason": "snapshot_message_sequence_invalid"}
    finally:
        await steps.close()
        await engine.dispose()


@pytest.mark.asyncio
async def test_sql_object_inspection_reports_locator_mismatch(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'secret-objects.db'}")
    objects = build_object_sql_metadata().tables["ai_objects"]
    digest = hashlib.sha256(b"").hexdigest()
    try:
        await provision_database(engine)
        async with engine.begin() as connection:
            await connection.execute(insert(objects).values(
                store_id="selected", object_key=b"secret-object-key", object_locator=digest,
                content_digest=digest, size=0,
            ))
        rows = SqlObjectStore(engine, store_id="selected").list_objects()
        try:
            with pytest.raises(AIError) as raised:
                await anext(rows)
            error = raised.value.to_safe_error(operation_id="test")
            assert error.code == ErrorCode.STORAGE_INTEGRITY_ERROR.value
            assert error.safe_details == {"phase": "object_list", "reason": "object_locator_mismatch"}
            assert engine.pool.checkedout() == 0
        finally:
            await rows.aclose()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_filesystem_object_reports_unsupported_metadata_version(tmp_path: Path) -> None:
    store = FilesystemObjectStore(tmp_path)
    key = "secret-object-key"
    value = b"secret object body"

    async def chunks():
        yield value

    await store.put(key, chunks(), expected_size=len(value), expected_digest=hashlib.sha256(value).hexdigest())
    metadata_file, = tmp_path.rglob("metadata.json")
    metadata = json.loads(metadata_file.read_text())
    metadata_file.write_text(json.dumps({**metadata, "version": metadata["version"] + 1}))
    with pytest.raises(AIError) as raised:
        await store.stat(key)
    error = raised.value.to_safe_error(operation_id="test")
    assert error.code == ErrorCode.STORAGE_VERSION_UNSUPPORTED.value
    assert error.safe_details == {"phase": "object_metadata", "reason": "metadata_version_unsupported"}


@pytest.mark.asyncio
async def test_sql_runtime_mutation_distinguishes_check_violation(tmp_path: Path) -> None:
    from linktools.ai.persistence._sql import SqlStateStore

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'secret-state.db'}")
    store = SqlStateStore(engine)
    try:
        await provision_database(engine)
        await store.initialize()
        async with engine.begin() as connection:
            await connection.execute(text("CREATE TABLE diagnostic_check (val INTEGER CHECK (val > 0))"))

        async def mutate(tx):
            await tx._execute(text("INSERT INTO diagnostic_check VALUES (0)"))

        with pytest.raises(AIError) as raised:
            await store.mutate(mutate)
        error = raised.value.to_safe_error(operation_id="test")
        assert error.code == ErrorCode.INTERNAL_ERROR.value
        assert error.retryable is False
        assert error.safe_details == {"phase": "runtime_storage_sql_mutation", "reason": "sql_integrity_check"}
    finally:
        await store.close()
        await engine.dispose()
