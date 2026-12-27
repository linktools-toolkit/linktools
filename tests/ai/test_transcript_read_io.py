#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded transcript reads retain their captured range and integrity checks."""

from linktools.ai.persistence import Persistence
import asyncio
import hashlib
from contextlib import aclosing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from linktools.ai.core import agent_conversation_id
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.persistence import _history, _step_message_content
from linktools.ai.persistence import NativeMessageRoot
from linktools.ai.persistence.contracts import ConversationHistoryRecord
from linktools.ai.persistence._step_contracts import AgentRunCheckpoint, AgentRunRecord
from linktools.ai.persistence.state import FactQuery, active_state_scope

from .test_history_projection_conformance import _message_content_records
from .test_incremental_projection_boundaries import _storage

pytestmark = pytest.mark.asyncio


async def _create_history(state: Persistence, history_id: str = "history") -> str:
    # These low-level transcript budgets are not a SQL Session SDK fixture.
    await state.conversation.histories.create(ConversationHistoryRecord(history_id, history_id, None, None, 0))
    return history_id


async def _materialize(
    state: Persistence, history_id: str, run_id: str, prompts: tuple[str, ...],
    messages: list[ModelMessage] | None = None,
) -> None:
    conversation_id = agent_conversation_id(namespace=state.namespace, tenant_id=state.tenant_id, execution_id=run_id)
    now = datetime.now(timezone.utc)
    await state.run_store.register_agent_run(AgentRunRecord(
        agent_run_id=run_id, agent_conversation_id=conversation_id, parent_agent_run_id=None, agent_id="default",
        metadata={"agent_id": "default", "history_id": history_id}, started_at=now,
    ))
    if messages is None:
        messages = [message for prompt in prompts for message in (
            ModelRequest(parts=[UserPromptPart(prompt)], conversation_id=conversation_id),
            ModelResponse(parts=[TextPart(f"answer:{prompt}")], conversation_id=conversation_id),
        )]
    await state.run_store.save_checkpoint(AgentRunCheckpoint(
        agent_run_id=run_id, step_index=len(messages), messages=messages, agent_conversation_id=conversation_id,
        parent_agent_run_id=None, agent_id="default", timestamp=now, state="complete",
        transcript_message_count_before=0,
    ))
    await state.run_store.materialize_conversation(agent_run_id=run_id)


def _listen_sql(engine: AsyncEngine, statements: list[tuple[str, object]]) -> object:
    def capture(_connection, _cursor, statement, parameters, _context, _executemany):
        statements.append((statement, parameters))

    event.listen(engine.sync_engine, "before_cursor_execute", capture)
    return capture


def _record_selects(statements: list[tuple[str, object]]) -> list[tuple[str, object]]:
    return [(sql, parameters) for sql, parameters in statements
            if sql.lstrip().upper().startswith("SELECT") and "AI_STATE_RECORDS" in sql.upper()]


@pytest.mark.parametrize("reader", ("owner", "session", "raw_context", "spans"))
async def test_bounded_transcript_read_has_a_metadata_io_budget(
    tmp_path: Path, reader: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'transcript.db'}")
    await provision_database(engine)
    state = Persistence(PersistenceStorage.sql(engine))
    await state.initialize(namespace="transcript-read-io", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "run", ("one", "two"))
        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        repository = archive.transcript_repository
        contents = await repository.content_archive()
        domain_partition = archive.state_store.store_key
        archive_partition = contents.store.store_key
        latest = await repository.latest_chunk(history_id)
        assert latest is not None and isinstance(latest.content, NativeMessageRoot)
        native_partition = latest.content.store_key
        body_ids: list[str] = []
        decode_body = _step_message_content.decode_payload_bytes

        def read_body(encoded, *, codec, raw_size):
            assert active_state_scope() is None
            raw = decode_body(encoded, codec=codec, raw_size=raw_size)
            body_ids.append(hashlib.sha256(raw).hexdigest())
            return raw

        monkeypatch.setattr(_step_message_content, "decode_payload_bytes", read_body)
        statements: list[tuple[str, object]] = []
        listener = _listen_sql(engine, statements)
        begins: list[object] = []
        def capture_begin(connection: object) -> None:
            begins.append(connection)
        event.listen(engine.sync_engine, "begin", capture_begin)
        try:
            if reader == "spans":
                spans = await repository.load_message_spans(
                    history_id, ((0, 1), (1, 4)),
                )
                messages = tuple(message for span in spans for message in span)
            elif reader == "raw_context":
                context = await repository.load_session_raw_model_context(
                    history_id, tenant_id="tenant", message_count=4,
                )
                messages = context.model_messages()
                assert all(value.source is not None for value in context.messages)
            else:
                stream = (
                    repository.iter_message_range(history_id, start=0, end=4)
                    if reader == "owner"
                    else repository.iter_session_message_range(
                        history_id, tenant_id="tenant", start=0, end=4,
                    )
                )
                messages = tuple([message async for message in stream])
            assert [message.parts[0].content for message in messages] == [
                "one", "answer:one", "two", "answer:two",
            ]
            # Domain head and fact discovery remain one bounded read snapshot.
            domain_records = [item for item in _record_selects(statements)
                              if domain_partition in item[1]]
            archive_records = [item for item in _record_selects(statements)
                               if archive_partition in item[1]]
            assert len(domain_records) == 1
            assert sum("FROM ai_state_facts" in statement for statement, _ in statements) == 1
            scopes: dict[str, set[int]] = {domain_partition: set(), native_partition: set()}
            scope_index = 0
            for statement, parameters in statements:
                if statement == "BEGIN":
                    scope_index += 1
                if statement.lstrip().upper().startswith(("SELECT", "WITH")):
                    for partition in scopes:
                        if partition in parameters:
                            scopes[partition].add(scope_index)
            assert len(scopes[domain_partition]) == len(scopes[native_partition]) == 1
            assert scopes[domain_partition] == scopes[native_partition]
            # Native bodies use one bounded range query, not generic archive rows.
            native_reads = [statement for statement, _ in statements
                            if "AI_MESSAGES" in statement.upper()
                            and statement.lstrip().upper().startswith(("SELECT", "WITH"))]
            assert archive_records == []
            assert len(native_reads) == 1
            assert "JOIN" in native_reads[0].upper()
            assert len(body_ids) == len(set(body_ids)) == 4
            # Keep the aggregate cost visible alongside the domain-only budget.
            assert len(_record_selects(statements)) + len(native_reads) == 2
            assert len(begins) == 1
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", listener)
            event.remove(engine.sync_engine, "begin", capture_begin)
    finally:
        await state.close()
        await engine.dispose()


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("reader", ("owner", "session"))
@pytest.mark.parametrize("page_size", (1, 64))
async def test_transcript_range_excludes_appends_after_reading_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    backend: str, reader: str, page_size: int,
) -> None:
    monkeypatch.setattr(_history, "_TRANSCRIPT_PAGE_SIZE", page_size)
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="transcript-read-cut", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one", "two"))
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository
        stream = (
            repository.iter_message_range(history_id, start=1, end=4)
            if reader == "owner"
            else repository.iter_session_message_range(
                history_id, tenant_id="tenant", start=1, end=4,
            )
        )
        first = await anext(stream)
        assert active_state_scope() is None
        await _materialize(state, history_id, "later", ("three",))
        messages = [first, *[message async for message in stream]]
        assert [message.parts[0].content for message in messages] == [
            "answer:one", "two", "answer:two",
        ]
        fresh = [message async for message in repository.iter_message_range(
            history_id, start=4, end=6,
        )]
        assert [message.parts[0].content for message in fresh] == ["three", "answer:three"]
        with pytest.raises(AIError) as error:
            _ = [message async for message in repository.iter_message_range(
                history_id, start=0, end=7,
            )]
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    finally:
        await state.close()


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("corruption", ("missing_tail", "overlap"))
@pytest.mark.parametrize("page_size", (1, 64))
async def test_transcript_range_checks_all_returned_facts_before_finishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    backend: str, corruption: str, page_size: int,
) -> None:
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="transcript-range-integrity", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one",))
        await _materialize(state, history_id, "second", ("two",))
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository
        store = repository._store
        stream = repository.transcript_stream(history_id)
        facts = await store.read(lambda tx: tx.list_facts(FactQuery(stream)))
        assert len(facts) == 2

        async def corrupt(transaction):
            owner = facts[0].owner_key
            record = await transaction.get_record(owner)
            assert record is not None
            assert await transaction.guard_record(owner, expected_storage_revision=record.storage_revision) is not None
            if corruption == "missing_tail":
                await transaction.delete_fact_streams(owner)
                await transaction.insert_fact(facts[0])
            else:
                await transaction.insert_fact(replace(facts[-1], sequence=facts[-1].sequence + 1))

        await store.mutate(corrupt)
        monkeypatch.setattr(_history, "_TRANSCRIPT_PAGE_SIZE", page_size)
        with pytest.raises(AIError) as error:
            _ = [message async for message in repository.iter_message_range(
                history_id, start=0, end=4,
            )]
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    finally:
        await state.close()


@pytest.mark.parametrize("backend", ("memory", "sqlite",))
@pytest.mark.parametrize("reader", ("owner", "session"))
@pytest.mark.parametrize("finish", ("close", "cancel"))
async def test_transcript_payload_and_yield_release_state_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    backend: str, reader: str, finish: str,
) -> None:
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="transcript-payload-scope", tenant_id="tenant")
    task = None
    try:
        history_id = await _create_history(state)
        attachment = BinaryContent(data=b"attachment body", media_type="image/png")
        await _materialize(state, history_id, "first", (), messages=[
            ModelRequest(parts=[UserPromptPart(content=[attachment])]),
            ModelResponse(parts=[TextPart(content="answer")]),
        ])
        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        repository = archive.transcript_repository
        latest = await repository.latest_chunk(history_id)
        assert latest is not None
        contents = await repository.content_archive()
        records = await _message_content_records(contents, (latest.content,))
        assert all(record.payload is None or record.payload.kind == "inline" for record in records)
        assert sum(len(record.payload.object_refs()) for record in records if record.payload is not None) == 1
        objects = contents._objects
        assert objects is not None
        original_open = objects.open
        reading = asyncio.Event()
        release = asyncio.Event()
        closed = asyncio.Event()
        if finish == "close":
            release.set()

        async def checked_open(key: str):
            assert active_state_scope() is None
            try:
                async with aclosing(original_open(key)) as body:
                    reading.set()
                    await release.wait()
                    async for chunk in body:
                        assert active_state_scope() is None
                        yield chunk
            finally:
                assert active_state_scope() is None
                closed.set()

        monkeypatch.setattr(objects, "open", checked_open)
        stream = (
            repository.iter_message_range(history_id, start=0, end=2)
            if reader == "owner"
            else repository.iter_session_message_range(
                history_id, tenant_id="tenant", start=0, end=2,
            )
        )
        if finish == "close":
            first = await anext(stream)
            content = first.parts[0].content
            assert len(content) == 1 and isinstance(content[0], BinaryContent)
            assert content[0].data == attachment.data
            assert content[0].media_type == attachment.media_type
            assert active_state_scope() is None
            await stream.aclose()
        else:
            task = asyncio.create_task(anext(stream))
            await asyncio.wait_for(reading.wait(), timeout=2)
            # A paused object body must not retain a state lock or transaction.
            await asyncio.wait_for(
                _create_history(state, "during-payload"), timeout=2,
            )
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await stream.aclose()
        assert closed.is_set()
        assert active_state_scope() is None
        await _create_history(state, "after-reader")
        assert await repository.get_head(history_id) is not None
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await state.close()


@pytest.mark.parametrize("reader", ("owner", "session", "spans"))
async def test_empty_transcript_range_validates_head_without_loading_facts(
    tmp_path: Path, reader: str,
) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'empty-range.db'}")
    await provision_database(engine)
    state = Persistence(PersistenceStorage.sql(engine))
    await state.initialize(namespace="transcript-empty-range", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one",))
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository

        async def read(start: int, end: int):
            if reader == "spans":
                return await repository.load_message_spans(
                    history_id, ((start, start), (end, end)),
                )
            stream = (
                repository.iter_message_range(history_id, start=start, end=end)
                if reader == "owner"
                else repository.iter_session_message_range(
                    history_id, tenant_id="tenant", start=start, end=end,
                )
            )
            return tuple([message async for message in stream])

        statements: list[tuple[str, object]] = []
        listener = _listen_sql(engine, statements)
        try:
            assert await read(0 if reader == "spans" else 2, 2) == (
                ((), ()) if reader == "spans" else ()
            )
            assert not any("FROM ai_state_facts" in statement for statement, _ in statements)
            with pytest.raises(AIError) as error:
                await read(3, 3)
            assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", listener)
    finally:
        await state.close()
        await engine.dispose()


@pytest.mark.parametrize("reader", ("owner", "session"))
async def test_transcript_first_yield_prefetches_only_one_bounded_fact_page(
    monkeypatch: pytest.MonkeyPatch, reader: str,
) -> None:
    from linktools.ai.persistence._memory_transaction import _MemoryTransaction

    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="transcript-lazy-page", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        monkeypatch.setattr(_history, "_TRANSCRIPT_CHUNK_MAX_MESSAGES", 1)
        await _materialize(state, history_id, "first", tuple(f"prompt:{index}" for index in range(35)))
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository
        stream_key = repository.transcript_stream(history_id)
        original = _MemoryTransaction.list_facts
        rows = []

        async def capture_facts(transaction, query):
            facts = await original(transaction, query)
            if query.stream_key == stream_key:
                assert query.limit is not None and query.limit <= 64
                rows.extend(facts)
            return facts

        monkeypatch.setattr(_MemoryTransaction, "list_facts", capture_facts)
        stream = (
            repository.iter_message_range(history_id, start=0, end=70)
            if reader == "owner"
            else repository.iter_session_message_range(
                history_id, tenant_id="tenant", start=0, end=70,
            )
        )
        assert (await anext(stream)).parts[0].content == "prompt:0"
        assert active_state_scope() is None
        assert 0 < len(rows) <= 64
        before_close = tuple(rows)
        await stream.aclose()
        assert tuple(rows) == before_close
        assert active_state_scope() is None
    finally:
        await state.close()


async def test_session_transcript_store_fallback_enlists_both_read_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from linktools.ai.persistence._memory import InMemoryStateStore

    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="transcript-separate-store", tenant_id="tenant")
    other = InMemoryStateStore(state.conversation.histories.state_store.storage_group)
    await other.initialize()
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one",))
        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        records = await archive.state_store.read(lambda tx: tx.scan_records())
        facts = await archive.state_store.read(lambda tx: tx.scan_facts())

        async def copy(transaction):
            await transaction.insert_records(records)
            await transaction.insert_facts(facts)

        await other.mutate(copy)
        repository = _history.TranscriptRepository(
            other, object_store=None, namespace="transcript-separate-store",
            tenant_id="tenant", runtime_domain=PersistenceDomain.CONVERSATION,
            history_repository=state.conversation.histories,
        )
        original = other.read
        read_separate = False

        async def read_enlisted(callback):
            nonlocal read_separate
            scope = active_state_scope()
            assert scope is not None
            assert other in scope.transactions
            assert state.conversation.histories.state_store in scope.transactions
            read_separate = True
            return await original(callback)

        monkeypatch.setattr(other, "read", read_enlisted)
        messages = [message async for message in repository.iter_session_message_range(
            history_id, tenant_id="tenant", start=0, end=2,
        )]
        assert [message.parts[0].content for message in messages] == ["one", "answer:one"]
        assert read_separate
        assert active_state_scope() is None
    finally:
        await other.close()
        await state.close()


@pytest.mark.parametrize("adapter", ("independent", "subclass"))
@pytest.mark.parametrize("result", ("valid", "missing", "mismatched_head"))
async def test_session_range_retains_custom_history_scalar_contract(
    adapter: str, result: str,
) -> None:
    from linktools.ai.persistence._conversation_repositories import ConversationHistoryRepositoryImpl

    state = Persistence(PersistenceStorage.in_memory())
    namespace = "transcript-custom-history"
    await state.initialize(namespace=namespace, tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one",))
        original = state.conversation.histories
        calls: list[str] = []

        class ScalarReads:
            async def get_in_transaction(self, transaction, history_id, *, tenant_id):
                calls.append("get")
                if result == "missing":
                    return None
                return await original.get_in_transaction(transaction, history_id, tenant_id=tenant_id)

            async def local_head_in_transaction(self, transaction, history_id):
                calls.append("head")
                count = await original.local_head_in_transaction(transaction, history_id)
                return count + (result == "mismatched_head")

            async def get_forest_roots_in_transaction(self, transaction, head_id, *, max_roots):
                calls.append("roots")
                return await original.get_forest_roots_in_transaction(transaction, head_id, max_roots=max_roots)

        class IndependentHistory(ScalarReads):
            state_store = original.state_store

        class CustomizedHistory(ScalarReads, ConversationHistoryRepositoryImpl):
            pass

        custom = (
            IndependentHistory() if adapter == "independent"
            else CustomizedHistory(original.state_store, namespace=namespace, tenant_id="tenant")
        )
        repository = _history.TranscriptRepository(
            original.state_store, object_store=None, namespace=namespace,
            tenant_id="tenant", runtime_domain=PersistenceDomain.CONVERSATION,
            history_repository=custom,
        )
        stream = repository.iter_session_message_range(
            history_id, tenant_id="tenant", start=0, end=2,
        )
        if result == "valid":
            messages = [message async for message in stream]
            assert [message.parts[0].content for message in messages] == ["one", "answer:one"]
            assert calls == ["get", "head", "roots"]
        else:
            with pytest.raises(AIError) as error:
                _ = [message async for message in stream]
            assert error.value.code is (
                ErrorCode.SESSION_HISTORY_UNAVAILABLE if result == "missing"
                else ErrorCode.STORAGE_INTEGRITY_ERROR
            )
            assert calls == (["get"] if result == "missing" else ["get", "head"])
    finally:
        await state.close()


@pytest.mark.parametrize("corruption", ("descriptor", "head", "owner", "domain", "tenant"))
@pytest.mark.parametrize("end", (0, 2))
async def test_batched_history_range_validates_descriptor_and_head(
    corruption: str, end: int,
) -> None:
    from linktools.ai.persistence.contracts import TranscriptOwnerDomain

    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="transcript-batch-integrity", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one",))
        histories = state.conversation.histories
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository

        async def corrupt(transaction):
            kind = "conversation_history" if corruption == "descriptor" else "transcript_head"
            key = histories._key(kind, (history_id,))
            stored = await transaction.get_record(key)
            assert stored is not None
            if corruption in {"descriptor", "head"}:
                assert await transaction.delete_record(key, expected_storage_revision=stored.storage_revision)
            else:
                head = repository.decode_head(stored)
                head = (
                    replace(head, owner_id="another-history") if corruption == "owner"
                    else replace(head, owner_domain=TranscriptOwnerDomain.TRACE)
                )
                changed = histories._stored("transcript_head", (history_id,), head)
                assert await transaction.replace_record(
                    replace(stored, data=changed.data, storage_revision=stored.storage_revision + 1),
                    expected_storage_revision=stored.storage_revision,
                )

        if corruption != "tenant":
            await histories.state_store.mutate(corrupt)
        with pytest.raises(AIError) as error:
            _ = [message async for message in repository.iter_session_message_range(
                history_id, tenant_id="other" if corruption == "tenant" else "tenant", start=0, end=end,
            )]
        assert error.value.code is (
            ErrorCode.SESSION_HISTORY_UNAVAILABLE if corruption == "descriptor"
            else ErrorCode.STORAGE_OWNER_MISMATCH if corruption == "tenant"
            else ErrorCode.STORAGE_INTEGRITY_ERROR
        )
    finally:
        await state.close()


@pytest.mark.parametrize("start", (0, 1))
async def test_invalid_seek_hint_falls_back_to_validated_facts(start: int) -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="transcript-seek-hint", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "first", ("one",))
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository

        async def corrupt_hint(transaction):
            key = repository._seek_key(history_id, 0)
            stored = await transaction.get_record(key)
            assert stored is not None
            assert await transaction.replace_record(
                replace(stored, data={"invalid_hint": True}, storage_revision=stored.storage_revision + 1),
                expected_storage_revision=stored.storage_revision,
            )

        await repository._store.mutate(corrupt_hint)
        messages = [message async for message in repository.iter_session_message_range(
            history_id, tenant_id="tenant", start=start, end=2,
        )]
        assert [message.parts[0].content for message in messages] == ["one", "answer:one"][start:]
    finally:
        await state.close()


@pytest.mark.parametrize("mismatch", ("namespace", "tenant"))
async def test_history_batch_does_not_bypass_transcript_scope(mismatch: str) -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="transcript-original", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        histories = state.conversation.histories
        repository = _history.TranscriptRepository(
            histories.state_store, object_store=None,
            namespace="transcript-other" if mismatch == "namespace" else "transcript-original",
            tenant_id="tenant-other" if mismatch == "tenant" else "tenant",
            runtime_domain=PersistenceDomain.CONVERSATION, history_repository=histories,
        )
        with pytest.raises(AIError) as error:
            _ = [message async for message in repository.iter_session_message_range(
                history_id, tenant_id="tenant", start=0, end=0,
            )]
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    finally:
        await state.close()


async def test_history_batch_preserves_head_decode_error_priority() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="transcript-error-priority", tenant_id="tenant")
    try:
        history_id = await _create_history(state)
        histories = state.conversation.histories
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository

        async def corrupt(transaction):
            stored = await transaction.get_record(histories._key("transcript_head", (history_id,)))
            assert stored is not None
            assert await transaction.delete_record(
                stored.key, expected_storage_revision=stored.storage_revision,
            )
            await transaction.insert_record(replace(
                stored, kind="other-kind", data={**stored.data, "v": 999},
            ))

        await histories.state_store.mutate(corrupt)
        with pytest.raises(AIError) as error:
            _ = [message async for message in repository.iter_session_message_range(
                history_id, tenant_id="tenant", start=0, end=0,
            )]
        assert error.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED
    finally:
        await state.close()


@pytest.mark.parametrize("reader", (
    "spans", "messages", "owner_range", "session_range", "raw_context", "context",
    "latest_checkpoint", "committed_checkpoint",
))
async def test_owner_content_read_survives_concurrent_native_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str,
) -> None:
    from sqlalchemy import text

    from linktools.ai.persistence import SqlStepStore

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'read-lifetime.db'}")
    async with engine.begin() as connection:
        await connection.execute(text("PRAGMA journal_mode=WAL"))
    await provision_database(engine)
    state = Persistence(PersistenceStorage.sql(engine))
    await state.initialize(namespace="native-read-lifetime", tenant_id="tenant")
    captured_owner = asyncio.Event()
    collected = asyncio.Event()
    task = None
    try:
        history_id = await _create_history(state)
        await _materialize(state, history_id, "run", ("retained",))
        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        history = archive.transcript_repository
        checkpoint = await archive.checkpoint_at_sequence(agent_run_id="run", checkpoint_sequence=1)
        original_capture = SqlStepStore.capture_message_roots
        paused = False

        async def capture_native(self, roots, **kwargs):
            nonlocal paused
            if roots and not paused:
                paused = True
                assert active_state_scope() is not None
                captured_owner.set()
                await collected.wait()
            load = await original_capture(self, roots, **kwargs)

            async def hydrate():
                assert active_state_scope() is None
                return await load()

            return hydrate

        monkeypatch.setattr(SqlStepStore, "capture_message_roots", capture_native)

        async def read():
            if reader == "spans":
                return (await history.load_message_spans(history_id, ((0, 2),)))[0]
            if reader == "messages":
                return await history.load_messages(history_id)
            if reader == "owner_range":
                return tuple([value async for value in history.iter_message_range(history_id, start=0, end=2)])
            if reader == "session_range":
                return tuple([value async for value in history.iter_session_message_range(
                    history_id, tenant_id="tenant", start=0, end=2,
                )])
            if reader == "raw_context":
                return (await history.load_session_raw_model_context(
                    history_id, tenant_id="tenant", message_count=2,
                )).model_messages()
            if reader == "context":
                return (await history.load_model_context(history_id)).model_messages()
            if reader == "latest_checkpoint":
                result = await archive.latest_checkpoint(agent_run_id="run")
                assert result is not None
                return result.messages
            return (await archive.load_committed_session_model_context(
                agent_run_id="run", checkpoint_sequence=1,
                projection_digest=checkpoint.projection_digest, tenant_id="tenant",
            )).model_messages()

        task = asyncio.create_task(read())
        await asyncio.wait_for(captured_owner.wait(), timeout=5)
        # Simulate the committed result of retiring all owners and collecting
        # their native rows while the reader is between owner and body queries.
        async with engine.begin() as connection:
            for table in ("ai_state_facts", "ai_state_records", "ai_execution_records",
                          "ai_message_sequences", "ai_messages"):
                await connection.execute(text(f"DELETE FROM {table}"))
        collected.set()
        messages = await asyncio.wait_for(task, timeout=5)
        assert [message.parts[0].content for message in messages] == ["retained", "answer:retained"]
        assert active_state_scope() is None
    finally:
        collected.set()
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await state.close()
        await engine.dispose()


@pytest.mark.parametrize("backend", ("memory", "sqlite"))
async def test_transcript_integrity_validates_all_paged_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    monkeypatch.setattr(_history, "_TRANSCRIPT_PAGE_SIZE", 1)
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="transcript-integrity-pages", tenant_id="tenant")
    try:
        repository = state.run_store.read_store(PersistenceDomain.CONVERSATION).transcript_repository
        for owner in ("a", "longer-owner", "last"):
            await repository.create_head(owner)
        validated = []
        validate = repository._validate_head_record

        async def validate_head(record):
            await validate(record)
            validated.append(repository.decode_head(record).owner_id)

        monkeypatch.setattr(repository, "_validate_head_record", validate_head)
        await repository.validate_integrity()
        assert sorted(validated) == ["a", "last", "longer-owner"]
    finally:
        await state.close()
