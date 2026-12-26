#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Failed stream attempts are trace evidence, never winning conversation history."""

import hashlib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryImage, FilePart, ModelRequest, ModelResponse, TextPart, UserPromptPart

from linktools.ai.core import ExecutionStatus, HmacCursorSigner, UsageMetrics, agent_conversation_id, agent_run_id
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model import ModelClientRequest
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.history._projection import StepExecutionHistoryReader
from linktools.ai.persistence._model_interaction import (
    StagedContextProjection, StagedContextSpan, StagedModelInteraction,
    StagedStreamAttemptRecord, build_inline_context_projection,
)
from linktools.ai.persistence import PersistenceDomain, Persistence
from linktools.ai.persistence.snapshots import SnapshotLimits
from linktools.ai.persistence._archive import PreparedArchive
from linktools.ai.persistence._domain_codec import _CURRENT_CODEC, _decode_domain, _encode_persisted_domain
from linktools.ai.persistence.codec import _decode_step_envelope, _encode_step_envelope
from linktools.ai.persistence.contracts import ModelInteractionRecord
from linktools.ai.persistence._step_contracts import AgentRunRecord
from linktools.ai.storage import InMemoryObjectStore, ObjectRef

from ._runtime_test_helpers import native_checkpoint, seed_native_snapshot
from .test_evaluation_retention import Offline
from .test_history_projection_conformance import _record

_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
_RUN = agent_run_id(namespace="stream-observation", tenant_id="tenant", execution_id="execution", agent_run_seq=1)
_CONVERSATION = agent_conversation_id(namespace="stream-observation", tenant_id="tenant", execution_id="execution")


def _run() -> AgentRunRecord:
    return AgentRunRecord(_RUN, agent_conversation_id=_CONVERSATION, metadata={"agent_run_seq": "1"})


def _storage(backend: str, root: Path) -> PersistenceStorage:
    if backend == "memory":
        return PersistenceStorage.in_memory()
    return PersistenceStorage.sqlite(root / "state.db")



async def _object_refs(state: Persistence) -> tuple[tuple[PersistenceDomain, ObjectRef], ...]:
    store = state.archive_object_store(PersistenceDomain.TRACE)
    return tuple([(PersistenceDomain.TRACE, ObjectRef(store.store_id, item.key, item.digest, item.size))
                  async for item in store.list_objects()])


def _staged(*, large: bool = False):
    payloads = {}

    def intern(raw: bytes) -> tuple[str, int]:
        digest = hashlib.sha256(raw).hexdigest()
        payloads[digest] = raw
        return digest, len(raw)

    request = (ModelRequest(parts=[UserPromptPart("synthetic request")]),)
    winner = (ModelResponse(parts=[TextPart("complete winner")]),)
    partial_parts = [TextPart("failed partial " + ("\n".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(8000)) if large else ""))]
    if large:
        partial_parts.append(FilePart(BinaryImage(data=b"partial attachment", media_type="image/png")))
    partial = (ModelResponse(parts=partial_parts, state="incomplete"),)
    failed = StagedStreamAttemptRecord(
        stream_attempt_seq=1, status="FAILED", started_at=_NOW, finished_at=_NOW,
        duration_ns=13, client_request_start=0, client_request_end=2,
        response_context=build_inline_context_projection(partial, intern),
        usage=UsageMetrics(1, 0, 10, 3), error_code=ErrorCode.MODEL_API_ERROR.value,
        error_type="ModelAPIError", retry_scheduled=True,
    )
    succeeded = replace(failed, stream_attempt_seq=2, status="SUCCEEDED", duration_ns=17,
                        client_request_start=2, client_request_end=2, response_context=None,
                        usage=UsageMetrics(1, 0, 11, 5), error_code=None, error_type=None, retry_scheduled=False)
    interaction = StagedModelInteraction(
        agent_run_id=_RUN, step_index=1, model_request_seq=1, purpose="agent", output_retry_index=None,
        model={"model_name": "synthetic"}, request_context=build_inline_context_projection(request, intern),
        request_envelope_digest=intern(b'{"streaming":true}')[0],
        response_context=build_inline_context_projection(winner, intern),
        status="SUCCEEDED", error_code=None, duration_ns=30, usage=UsageMetrics(2, 0, 21, 8),
        started_at=_NOW, finished_at=_NOW,
        client_requests=(ModelClientRequest("synthetic", None), ModelClientRequest("synthetic", None)),
        stream_attempts=(failed, succeeded),
    )
    return interaction, payloads, request, winner, partial


def _interrupted(status: str, *, large: bool = False):
    interaction, payloads, request, response, partial = _staged(large=large)
    failed, succeeded = interaction.stream_attempts
    response = (replace(response[0], parts=[*response[0].parts, *partial[0].parts], state="interrupted"),)

    def intern(raw: bytes) -> tuple[str, int]:
        digest = hashlib.sha256(raw).hexdigest()
        payloads[digest] = raw
        return digest, len(raw)

    interaction = replace(
        interaction, status=status, error_code=ErrorCode.MODEL_API_ERROR.value,
        response_context=build_inline_context_projection(response, intern),
        stream_attempts=(
            replace(succeeded, stream_attempt_seq=1, client_request_start=0, client_request_end=1),
            replace(failed, stream_attempt_seq=2, client_request_start=1, client_request_end=2,
                    status="CANCELLED" if status == "CANCELLED" else "FAILED",
                    response_context=None, retry_scheduled=False),
        ),
    )
    return interaction, payloads, request, response


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
@pytest.mark.parametrize("status", ("FAILED", "CANCELLED"))
async def test_interrupted_stream_aggregate_stays_trace_only(
    tmp_path: Path, backend: str, status: str,
) -> None:
    staged, payloads, request, response = _interrupted(status)
    run = _run()
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="stream-observation", tenant_id="tenant")
    await state.execution.executions.create_execution(_record(ExecutionStatus.STARTED, 1))
    try:
        trace = state.run_store.read_store(PersistenceDomain.TRACE)
        checkpoint = state.run_store.read_store(PersistenceDomain.CHECKPOINT)
        prepared = PreparedArchive()
        records = await trace.prepare_interactions(run, (staged,), payloads.__getitem__, prepared=prepared)
        record, = records
        await trace.sync_projection(run, events=(), checkpoints=(), interactions=records,
                                    execution_id="execution", archive=prepared)
        resolved = await trace.resolve_model_interactions(records, include_client_requests=True)
        assert resolved[0][1] == response
        assert all(attempt.response_context is None for attempt in record.stream_attempts)
        with pytest.raises(AIError) as rejected:
            record.validate_storage_domain(PersistenceDomain.CHECKPOINT)
        assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        native = native_checkpoint().store
        state.run_store.bind_step_store(native)
        continuation = [replace(request[0], run_id=_RUN)]
        await seed_native_snapshot(native, run_id=_RUN, messages=continuation, state="interrupted")
        saved = await checkpoint.latest_checkpoint(agent_run_id=_RUN, include_interrupted=True)
        assert saved is not None and saved.messages == continuation
        assert saved.context_messages == continuation
        assert await checkpoint.list_model_interactions(agent_run_id=_RUN) == []
        assert await checkpoint.model_interaction_count(agent_run_id=_RUN) == 0
        assert [message async for message in trace.iter_messages(agent_run_id=_RUN)] == []
        assert record.usage == staged.usage
        assert await trace.resolve_model_interactions(records, include_client_requests=True) == resolved
        unobserved = replace(staged, model_request_seq=2, stream_attempts=None)
        old = await trace.prepare_interactions(run, (unobserved,), payloads.__getitem__, prepared=prepared)
        await trace.sync_projection(run, events=(), checkpoints=(), interactions=old,
                                    execution_id="execution", archive=prepared)
        assert (await trace.resolve_model_interactions(old))[0][1] == response
        assert await checkpoint.latest_checkpoint(agent_run_id=_RUN, include_interrupted=True) == saved
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "sqlite"))
async def test_stream_attempts_round_trip_relocate_and_omit_content(tmp_path: Path, backend: str) -> None:
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="stream-observation", tenant_id="tenant")
    await state.execution.executions.create_execution(_record(ExecutionStatus.STARTED, 1))
    staged, payloads, request, winner, partial = _staged()
    prepared = PreparedArchive()
    try:
        trace = state.run_store.read_store(PersistenceDomain.TRACE)
        run = _run()
        records = await trace.prepare_interactions(run, (staged,), payloads.__getitem__, prepared=prepared)
        record, = records
        assert _decode_step_envelope(_encode_step_envelope(record)) == record
        await trace.sync_projection(run, events=(), checkpoints=(), interactions=records,
                                    execution_id="execution", archive=prepared)
        resolved = await trace.resolve_model_interactions(records, include_client_requests=True)
        assert resolved == [(request, winner, b'{"streaming":true}', staged.client_requests, (partial, None))]
        assert await trace.resolve_model_interaction(record, include_client_requests=True) == resolved[0]
        assert [message async for message in trace.iter_messages(agent_run_id=_RUN)] == []
        hidden = await trace.resolve_model_interaction(record, include_content=False)
        assert hidden == (None, None, None, None, (None, None))
        reader = StepExecutionHistoryReader(
            namespace="stream-observation", executions=state.execution.executions, store=trace,
            cursor_signer=HmacCursorSigner("synthetic", b"synthetic-cursor-key"),
        )
        page = await reader.model_interactions("execution", tenant_id="tenant", cursor=None, limit=10)
        item, = page.items
        assert item.response["parts"][0]["content"] == "complete winner"
        assert item.stream_attempts[0].response["parts"][0]["content"] == partial[0].parts[0].content
        assert item.stream_attempts[1].response is None
        assert item.stream_attempts[0].client_request_end == 2
        page = await reader.model_interactions("execution", tenant_id="tenant", cursor=None, limit=10,
                                               include_content=False)
        light, = page.items
        assert all(attempt.response is None for attempt in light.stream_attempts)
        assert light.stream_attempts[0].usage == staged.stream_attempts[0].usage
        native = native_checkpoint().store
        state.run_store.bind_step_store(native)
        continuation = [replace(request[0], run_id=_RUN), replace(winner[0], run_id=_RUN)]
        await seed_native_snapshot(native, run_id=_RUN, messages=continuation)
        checkpoint = state.run_store.read_store(PersistenceDomain.CHECKPOINT)
        saved = await checkpoint.latest_checkpoint(agent_run_id=_RUN)
        assert saved is not None and saved.messages == continuation
        assert saved.context_messages == continuation
        assert await checkpoint.list_model_interactions(agent_run_id=_RUN) == []
        with pytest.raises(AIError) as rejected:
            record.validate_storage_domain(PersistenceDomain.CHECKPOINT)
        assert rejected.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        relocated_state = Persistence(_storage(backend, tmp_path / "relocated"))
        await relocated_state.initialize(namespace="stream-observation", tenant_id="tenant")
        try:
            await relocated_state.execution.executions.create_execution(_record(ExecutionStatus.STARTED, 1))
            target = relocated_state.run_store.read_store(PersistenceDomain.TRACE)
            relocation = PreparedArchive()
            relocated = await target.prepare_relocated_interactions(records, resolved, prepared=relocation)
            await target.sync_projection(run, events=(), checkpoints=(), interactions=relocated,
                                         execution_id="execution", archive=relocation)
            projected = await target.resolve_model_interactions(relocated, include_client_requests=True)
            assert projected == resolved
            assert relocated[0].usage == record.usage
            assert relocated[0].stream_attempts[0].response_context is not None
            assert relocated[0].stream_attempts[1].response_context is None
            assert await checkpoint.latest_checkpoint(agent_run_id=_RUN) == saved
        finally:
            await relocated_state.close()
        with pytest.raises(AIError) as changed:
            await trace.sync_projection(run, events=(), checkpoints=(),
                interactions=(replace(record, stream_attempts=()),), execution_id="execution", archive=prepared)
        assert changed.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    finally:
        await state.close()


def test_stream_attempt_metadata_requires_ordered_actual_ranges_and_separate_partial() -> None:
    interaction, _, _, _, _ = _staged()
    first, winner = interaction.stream_attempts
    for changes in ({"stream_attempt_seq": 0}, {"client_request_end": -1},
                    {"status": "SUCCEEDED"}, {"status": "CANCELLED"}, {"duration_ns": True},
                    {"response_context": StagedContextProjection((StagedContextSpan(0, 1),))}):
        with pytest.raises((ValueError, TypeError)):
            replace(first, **changes)
    for attempts in ((winner, first), (first, replace(winner, stream_attempt_seq=3)),
                     (first, replace(winner, client_request_start=1)),
                     (first, replace(winner, client_request_end=3))):
        with pytest.raises(ValueError):
            replace(interaction, stream_attempts=attempts)


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", (False, True))
async def test_old_missing_attempts_and_observed_empty_remain_distinct(observed: bool) -> None:
    interaction, payloads, _, _, _ = _staged()
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="stream-observation", tenant_id="tenant")
    try:
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        record, = await archive.prepare_interactions(_run(),
            (replace(interaction, stream_attempts=() if observed else None),), payloads.__getitem__,
            prepared=PreparedArchive())
        wire = _encode_persisted_domain(record)
        assert ("stream_attempts" in wire["fields"]) is observed
        assert _decode_domain(wire, ModelInteractionRecord, _CURRENT_CODEC, persisted=True) == record
        wire["fields"].pop("stream_attempts", None)
        legacy = _decode_domain(wire, ModelInteractionRecord, _CURRENT_CODEC, persisted=True)
        assert legacy.stream_attempts is None
        wire["fields"]["stream_attempts"] = {"$tuple": ["invalid"]}
        with pytest.raises(AIError):
            _decode_domain(wire, ModelInteractionRecord, _CURRENT_CODEC, persisted=True)
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("sqlite",))
@pytest.mark.parametrize("interrupted", (None, "FAILED", "CANCELLED"))
async def test_failed_partial_survives_snapshot_and_owned_cleanup(
    tmp_path: Path, backend: str, interrupted: str | None,
) -> None:
    if interrupted:
        staged, payloads, request, winner = _interrupted(interrupted, large=True)
        attempt_responses = (None, None)
    else:
        staged, payloads, request, winner, partial = _staged(large=True)
        attempt_responses = (partial, None)
    state = Persistence(_storage(backend, tmp_path))
    await state.initialize(namespace="stream-observation", tenant_id="tenant")
    await state.execution.executions.create_execution(_record(ExecutionStatus.STARTED, 1))
    try:
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        prepared = PreparedArchive()
        run = _run()
        records = await archive.prepare_interactions(run, (staged,), payloads.__getitem__, prepared=prepared)
        await archive.sync_projection(run, events=(), checkpoints=(), interactions=records,
                                     execution_id="execution", archive=prepared)
        refs = await _object_refs(state)
        assert refs
        assert (await state.purge_unreferenced_objects(refs, exclusive=Offline())).retained == refs
    finally:
        await state.close()
    objects = InMemoryObjectStore("snapshot")
    limits = SnapshotLimits(max_entries=100, max_bytes=2 * 1024 * 1024)
    reader = Persistence(_storage(backend, tmp_path))
    await reader.initialize(namespace="stream-observation", tenant_id="tenant", read_only=True)
    try:
        snapshot = await reader.export_snapshot(object_store=objects, limits=limits)
    finally:
        await reader.close()
    root = tmp_path / "restored"
    await Persistence.restore_snapshot(snapshot, object_store=objects, root=root, limits=limits)
    restored = Persistence(PersistenceStorage.from_root(root))
    await restored.initialize(namespace="stream-observation", tenant_id="tenant")
    try:
        archive = restored.run_store.read_store(PersistenceDomain.TRACE)
        records = await archive.list_model_interactions(agent_run_id=_RUN)
        resolved = await archive.resolve_model_interactions(records)
        assert resolved == [(request, winner, b'{"streaming":true}', None, attempt_responses)]
        assert [message async for message in archive.iter_messages(agent_run_id=_RUN)] == []
        refs = await _object_refs(restored)
        await archive.release_agent_run(_RUN, execution_id="execution")
        assert (await restored.purge_unreferenced_objects(refs, exclusive=Offline())).deleted == refs
    finally:
        await restored.close()


@pytest.mark.asyncio
async def test_successful_continuation_segments_share_one_canonical_response() -> None:
    staged, payloads, request, response, partial = _staged()
    failed, succeeded = staged.stream_attempts
    first = replace(succeeded, stream_attempt_seq=1, client_request_start=0, client_request_end=0,
                    usage=UsageMetrics(1, 0, 5, 2))
    staged = replace(staged, stream_attempts=(first, replace(failed, stream_attempt_seq=2),
                                             replace(succeeded, stream_attempt_seq=3)),
                     usage=UsageMetrics(3, 0, 26, 10))
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="stream-observation", tenant_id="tenant")
    await state.execution.executions.create_execution(_record(ExecutionStatus.STARTED, 1))
    try:
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        prepared = PreparedArchive()
        record, = await archive.prepare_interactions(_run(), (staged,), payloads.__getitem__, prepared=prepared)
        await archive.sync_projection(_run(), events=(), checkpoints=(), interactions=(record,),
                                     execution_id="execution", archive=prepared)
        recovered = _decode_step_envelope(_encode_step_envelope(record))
        assert [attempt.status for attempt in recovered.stream_attempts] == ["SUCCEEDED", "FAILED", "SUCCEEDED"]
        resolved = await archive.resolve_model_interaction(recovered)
        assert resolved == (request, response, b'{"streaming":true}', None, (None, partial, None))
        assert recovered.usage == UsageMetrics(3, 0, 26, 10)
    finally:
        await state.close()
