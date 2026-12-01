#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Context metadata is captured together before loading any payloads."""

from linktools.ai.persistence import Persistence
from hashlib import sha256
from pathlib import Path

import pytest
from sqlalchemy import event

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence.state import active_state_scope, record_key

from .test_incremental_projection_boundaries import _storage
from .test_transcript_read_io import _create_history, _materialize

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("reader", ("owner", "session"))
async def test_empty_context_batches_projection_and_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str,
) -> None:
    state = Persistence(_storage("sqlite", tmp_path))
    await state.initialize(namespace="context-metadata", tenant_id="tenant")
    try:
        owner = await _create_history(state)
        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        repository = archive.transcript_repository
        engine = archive.state_store.storage_group.context.engine.sync_engine
        statements: list[str] = []

        def capture(_connection, _cursor, statement, _parameters, _context, _many):
            statements.append(statement.split()[0].upper())

        async def separate_reads(owner_id):
            projection = await repository.load_projection(owner_id)
            return projection, await repository.get_head(owner_id) if projection is None else None

        cold_queries = []

        def capture_cold(_connection, _cursor, statement, parameters, _context, _many):
            cold_queries.append((statement, parameters))

        # Session creation already established and retained the archive identity.
        assert archive.state_store.storage_group.opened_archive is not None
        event.listen(engine, "before_cursor_execute", capture_cold)
        try:
            cold = (await repository.load_session_model_context(owner, tenant_id="tenant")
                    if reader == "session" else await repository.load_model_context(owner))
        finally:
            event.remove(engine, "before_cursor_execute", capture_cold)
        assert cold.model_messages() == ()
        cold_selects = [(sql, parameters) for sql, parameters in cold_queries if sql.startswith("SELECT")]
        scope_key = record_key("", "", "archive", "archive_scope", ("archive_scope_id",))
        scope_locator = sha256(scope_key).hexdigest()
        assert sum(scope_key in parameters or scope_locator in parameters for _, parameters in cold_selects) == 0
        assert len(cold_selects) == 1
        assert not any(name in sql for sql, _ in cold_selects
                       for name in ("ai_messages", "ai_message_sequences", "ai_objects"))
        assert not any(sql.split()[0].upper() in {"INSERT", "UPDATE", "DELETE"} for sql, _ in cold_queries)
        # Both alternatives now use the same established archive scope.
        assert await archive.state_store.storage_group.open_archive() is not None

        results, counts = [], []
        for baseline in (True, False):
            statements.clear()
            with monkeypatch.context() as patch:
                if baseline:
                    patch.setattr(repository, "_load_context_metadata", separate_reads)
                event.listen(engine, "before_cursor_execute", capture)
                try:
                    result = await repository.load_session_model_context(owner, tenant_id="tenant") if reader == "session" else await repository.load_model_context(owner)
                    results.append(result)
                finally:
                    event.remove(engine, "before_cursor_execute", capture)
            counts.append((statements.count("SELECT"), statements.count("BEGIN")))
            assert not set(statements) & {"INSERT", "UPDATE", "DELETE"}
        assert results[0] == results[1]
        assert results[1].model_messages() == ()
        assert counts == ([(1, 1), (1, 1)] if reader == "session" else [(2, 1), (1, 1)])
    finally:
        await state.close()


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("reader", ("owner", "session"))
async def test_context_metadata_keeps_projection_precedence_and_releases_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, reader: str,
) -> None:
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="context-metadata", tenant_id="tenant")
    try:
        owner = await _create_history(state)
        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        repository = archive.transcript_repository
        await _materialize(state, owner, "run", ("one",))
        capture = repository.capture_projected_contexts
        hydrated = False

        async def capture_checked(*args):
            load = await capture(*args)

            async def hydrate():
                nonlocal hydrated
                assert active_state_scope() is None
                hydrated = True
                return await load()

            return hydrate

        monkeypatch.setattr(repository, "capture_projected_contexts", capture_checked)
        context = await repository.load_session_model_context(owner, tenant_id="tenant") if reader == "session" else await repository.load_model_context(owner)
        assert hydrated
        assert [message.parts[0].content for message in context.model_messages()] == ["one", "answer:one"]

        # A projection remains authoritative; the unused head is not decoded.
        decode = repository._decode_head
        def reject_head(_record):
            raise AssertionError("the projection path must not decode an unused head")
        monkeypatch.setattr(repository, "_decode_head", reject_head)
        projection, head = await repository._load_context_metadata(owner)
        assert projection is not None and head is None
        monkeypatch.setattr(repository, "_decode_head", decode)
    finally:
        await state.close()


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("reader", ("owner", "session"))
async def test_empty_context_requires_head_before_session_descriptor(
    tmp_path: Path, backend: str, reader: str,
) -> None:
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="context-metadata", tenant_id="tenant")
    try:
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository
        with pytest.raises(AIError) as error:
            if reader == "session":
                await repository.load_session_model_context("missing", tenant_id="tenant")
            else:
                await repository.load_model_context("missing")
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert active_state_scope() is None
    finally:
        await state.close()
