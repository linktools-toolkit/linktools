#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable native roots retain their sole body owner across partial exports."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, FilePart, ModelResponse, TextPart
from sqlalchemy import event as sql_event
from sqlalchemy.engine.interfaces import CacheStats

from linktools.ai.steps import native_store_key, encode_native_store_key
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model.messages import encode_model_messages
from linktools.ai.persistence import Persistence, PersistenceDomain, PersistenceStorage, SqlStepStore
from linktools.ai.persistence._snapshot import validate_snapshot_native_rows, decode_native_message_row
from linktools.ai.persistence._archive import ContentRecord
from linktools.ai.persistence._step_contracts import AgentRunCheckpoint
from linktools.ai.persistence.snapshots import RuntimeSnapshotOperations, SnapshotLimits, snapshot_manifest_identity
from linktools.ai.storage import InMemoryObjectStore, read_object

from .test_step_archive_read_boundaries import _archive


_LIMITS = SnapshotLimits(10000, 10 * 1024 * 1024)


@pytest.mark.asyncio
@pytest.mark.parametrize("object_payload", (False, True))
async def test_partial_trace_snapshot_restores_native_bodies_and_rekeys_group(
    tmp_path: Path, object_payload: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    objects = InMemoryObjectStore("portable")
    message = ModelResponse(parts=[TextPart("native portable body" * 2000), *([
        FilePart(content=BinaryContent(b"portable image", media_type="image/png")),
    ] if object_payload else [])])
    (tmp_path / "source").mkdir()
    async with _archive(tmp_path / "source", "sqlite") as (state, archive, run):
        native = SqlStepStore(archive.state_store.context, namespace=state.namespace, tenant_id=state.tenant_id)
        await native.initialize(local=True)
        archive.transcript_repository.bind_native_message_store(native)
        try:
            batch = await archive.prepare_checkpoints(
                run, (AgentRunCheckpoint("run", 1, [message], transcript_message_count_before=0),),
            )
            await archive.sync_prepared_projection(run, events=(), checkpoints=batch.checkpoints,
                                                  execution_id="execution", producer_generation=1)
            resources = replace(state.snapshot_resources(), read_only=True,
                                durable_domains=frozenset({PersistenceDomain.TRACE}))
            from linktools.ai.persistence.state import active_state_scope
            source_objects = state.archive_object_store(PersistenceDomain.TRACE)
            original_open = source_objects.open
            async def read_outside_sql(key):
                assert active_state_scope() is None
                async for chunk in original_open(key):
                    yield chunk
            monkeypatch.setattr(source_objects, "open", read_outside_sql)
            operations = RuntimeSnapshotOperations(resources, require_ready=lambda: None)
            engine = archive.state_store.context.engine.sync_engine
            reads = []

            def capture(_connection, _cursor, statement, _parameters, context, _many):
                if statement.startswith((
                    "SELECT ai_message_sequences.store_key, ai_message_sequences.sha256, ai_message_sequences.message_sha256",
                    "SELECT ai_messages.store_key, ai_messages.sha256, ai_messages.message",
                )):
                    reads.append((statement, context.cache_hit))

            sql_event.listen(engine, "before_cursor_execute", capture)
            try:
                ref = await operations.export_snapshot(object_store=objects, limits=_LIMITS)
                first_reads = [statement for statement, _ in reads]
                assert len(first_reads) == 2
                reads.clear()
                repeat = await operations.export_snapshot(object_store=objects, limits=_LIMITS)
                assert reads == [(statement, CacheStats.CACHE_HIT) for statement in first_reads]
            finally:
                sql_event.remove(engine, "before_cursor_execute", capture)
            assert ref == repeat
        finally:
            await native.close()
    manifest = json.loads(await read_object(objects, ref.key, expected_digest=ref.digest, expected_size=ref.size))
    assert set(manifest["domains"]) == {"trace"}
    assert len(manifest["native_messages"]) == 1
    assert len(manifest["native_messages"][0]["messages"]) == 1
    assert not manifest["archives"]
    assert bool(manifest["objects"]) is object_payload
    original_group = manifest["native_messages"][0]["group_id"]
    from linktools.ai.persistence import _archive_closure, snapshots
    original_apply = snapshots.apply_prepared_snapshot
    original_decode = _archive_closure.decode_payload_bytes
    apply_calls, apply_decodes = 0, []

    async def observe_apply(*args, **kwargs):
        nonlocal apply_calls
        apply_calls += 1
        def observe_decode(*args, **kwargs):
            apply_decodes.append(1)
            return original_decode(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(_archive_closure, "decode_payload_bytes", observe_decode)
            await original_apply(*args, **kwargs)

    monkeypatch.setattr(snapshots, "apply_prepared_snapshot", observe_apply)
    if not object_payload:
        import base64
        import hashlib
        from linktools.ai.storage import ObjectRef

        broken = json.loads(json.dumps(manifest))
        row = broken["native_messages"][0]["messages"][0]
        assert row["compression"] == "zlib"
        row["message"] = base64.b64encode(base64.b64decode(row["message"])[:-1]).decode("ascii")
        payload = json.dumps(broken).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        async def chunks():
            yield payload
        stat = await objects.put("broken", chunks(), expected_size=len(payload), expected_digest=digest)
        with pytest.raises(AIError) as rejected:
            await Persistence.restore_snapshot(ObjectRef(objects.store_id, stat.key, stat.digest, stat.size),
                object_store=objects, root=tmp_path / "broken-target", limits=_LIMITS)
        assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert apply_calls == 0

    target = tmp_path / "target"
    await Persistence.restore_snapshot(ref, object_store=objects, root=target, limits=_LIMITS)
    assert apply_calls == 1
    assert not apply_decodes, "applying admitted native rows must not decompress them again"
    async with Persistence.open("archive-boundaries", tenant_id="tenant",
                                storage=PersistenceStorage.from_root(target), read_only=True) as restored:
        archive = restored.run_store.read_store(PersistenceDomain.TRACE)
        recovered = [item async for item in archive.iter_messages(agent_run_id="run")]
        assert encode_model_messages(recovered) == encode_model_messages([message])
        assert recovered[0].parts[0] == message.parts[0]
        if object_payload:
            assert recovered[0].parts[1].content.data == b"portable image"
        resources = replace(restored.snapshot_resources(), durable_domains=frozenset({PersistenceDomain.TRACE}))
        second = await RuntimeSnapshotOperations(resources, require_ready=lambda: None).export_snapshot(
            object_store=objects, limits=_LIMITS)
    result = json.loads(await read_object(objects, second.key, expected_digest=second.digest, expected_size=second.size))
    assert result["native_messages"][0]["group_id"] != original_group
    before = ContentRecord.from_native_row(decode_native_message_row(manifest["native_messages"][0]["messages"][0]))
    after = ContentRecord.from_native_row(decode_native_message_row(result["native_messages"][0]["messages"][0]))
    assert before.raw_digest == after.raw_digest
    assert before.raw_size == after.raw_size
    assert snapshot_manifest_identity(result) == snapshot_manifest_identity(manifest)
    if object_payload:
        before_ref, = before.object_refs()
        after_ref, = after.object_refs()
        assert original_group in before_ref.key and original_group not in after_ref.key
        assert (before_ref.digest, before_ref.size) == (after_ref.digest, after_ref.size)
        assert before.payload.digest == after.payload.digest
    assert result["native_messages"][0]["sequences"] == manifest["native_messages"][0]["sequences"]


@pytest.mark.parametrize("change", ["audit", "duplicate", "partition", "count", "body"])
def test_native_transport_rejects_nonsemantic_or_malformed_rows(change: str) -> None:
    sequence = {"store_key": encode_native_store_key(native_store_key("a", "tenant")), "sha256": "b" * 64, "message_sha256": "c" * 64,
                "tree_count": 1, "left_sha256": None, "right_sha256": None, "next_sha256": None}
    message = {"store_key": encode_native_store_key(native_store_key("a", "tenant")), "sha256": "c" * 64, "message": "W10=",
               "compression": "raw", "raw_size": 2, "payload_json": None}
    sequences, messages = [sequence], [message]
    if change == "audit":
        message["id"] = 1
    elif change == "duplicate":
        sequences.append(dict(sequence))
    elif change == "partition":
        message["store_key"] = "not a digest"
    elif change == "count":
        sequence["tree_count"] = True
    else:
        message["message"] = {}
    with pytest.raises(AIError) as rejected:
        validate_snapshot_native_rows(sequences, messages)
    assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
