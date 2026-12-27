#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Contract tests for model interaction projection primitives."""
from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import _wait_for_committed, model_features

from linktools.ai.persistence import Persistence
import sqlite3
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    InstructionPart,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.test import TestModel

from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import JsonValue, TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.persistence import PersistenceDomain
from linktools.ai.model._attachment import bind_tool_return_attachments, input_attachment_views
from linktools.ai.runtime._agent_run_recorder import AgentRunRecorder
from linktools.ai.observe.journal import MODEL_USAGE_OUTPUT_METADATA_KEY, ModelRequestJournal
from linktools.ai.persistence._model_interaction import (
    StagedContextInline,
    StagedContextProjection,
    StagedContextSpan,
    StagedModelInteraction,
    build_context_projection,
    model_identity,
    project_public_messages,
    request_envelope,
)
from linktools.ai.persistence._staging_step_archive import StagingAgentRunStore
from linktools.ai.persistence._step_contracts import AgentRunCheckpoint, AgentRunRecord


from linktools.ai.capability import TraceCapability


class _TextModelBinding:
    route_id = "default"
    provider = "test"
    model_identity = "test:test"
    model_digest = "d" * 64
    contract: dict[str, JsonValue] = {
        "provider": "test",
        "model": "test",
    }

    def materialize(self) -> TestModel:
        return TestModel(custom_output_text="ok")


class _TextModels(_TextModelBinding):
    pass


def _agent_group() -> RuntimeFeatures[object]:
    group = RuntimeFeatures[object]("application")
    group.capability(TraceCapability(), scope="runtime")
    group.agent("default", model="default", allow_tools=())
    return group


@pytest.mark.asyncio
async def test_session_projections_do_not_copy_previous_response_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = "assistant-" * 256
    monkeypatch.setattr(_TextModelBinding, "materialize", lambda self: TestModel(custom_output_text=response))
    database = tmp_path / "state.db"
    sizes = []
    features = _agent_group()
    configure_execution(features, retain_history=True)
    class HostAuthorization(TenantAuthorizationPolicy):
        """Authorize the synthetic host's native session."""

    async with Runtime.open(
        "response-growth", storage=PersistenceStorage.sqlite(database),
        features=model_features(_TextModels(), features), authorization=HostAuthorization(),
    ) as runtime:
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        for index in range(8):
            turn = await runtime.sessions.start_turn(
                "session", f"turn-{index}:" + "user-" * 400, agent="default",
                principal=principal, idempotency_key=f"turn-{index}",
            )
            assert (await turn.wait_final(timeout_seconds=10)).status == "SUCCEEDED"
            interactions = await _wait_for_committed(
                lambda: runtime.history.turn_model_interactions(
                    "session", turn.key.turn_id, principal=principal, local_workspace=True, include_content=True,
                ), lambda page: len(page.items) == 1,
            )
            messages = interactions.items[0]["request"]["messages"]
            assert len(messages) == 2 * index + 1
            if index in (3, 7):
                with sqlite3.connect(database) as connection:
                    interactions_size, = connection.execute(
                        "SELECT SUM(length(payload_json)) FROM ai_state_records WHERE kind = 'model_interaction'"
                    ).fetchone()
                    message_size, = connection.execute("SELECT SUM(raw_size) FROM ai_messages").fetchone()
                    sizes.append((interactions_size, message_size))
    first, second = sizes
    for early, late in zip(first, second, strict=True):
        assert 0 < early < late < 2.6 * early


def _journal() -> ModelRequestJournal:
    return ModelRequestJournal(
        source_namespace="workspace",
        tenant_id="tenant",
        execution_id="execution",
        agent_run_id="run",
    )


def _cancelled_interaction(sequence: int = 1) -> StagedModelInteraction:
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return StagedModelInteraction(
        agent_run_id="run",
        step_index=1,
        model_request_seq=sequence,
        purpose="agent",
        output_retry_index=None,
        model={"route_id": "default"},
        request_context=StagedContextProjection(()),
        request_envelope_digest="a" * 64,
        response_context=None,
        status="CANCELLED",
        error_code=None,
        duration_ns=0,
        usage=None,
        started_at=timestamp,
        finished_at=timestamp,
    )


def test_context_projection_retains_spans_and_deduplicates_inline_payloads() -> None:
    source = tuple(
        ModelRequest(parts=[UserPromptPart(value)]) for value in ("one", "two")
    )
    payloads: dict[str, bytes] = {}

    def intern(value: bytes) -> tuple[str, int]:
        import hashlib

        digest = hashlib.sha256(value).hexdigest()
        payloads.setdefault(digest, value)
        return digest, len(value)

    summary = ModelRequest(parts=[UserPromptPart("summary")])
    projection = build_context_projection(source, (source[0], summary, summary), intern)

    assert len(projection.items) == 3
    assert isinstance(projection.items[0], StagedContextSpan)
    assert isinstance(projection.items[1], StagedContextInline)
    assert projection.items[1].payload_digest == next(iter(payloads))
    assert len(payloads) == 1


def test_public_model_messages_replace_binary_body_with_metadata() -> None:
    message = ModelRequest(
        parts=[UserPromptPart([BinaryContent(b"image", media_type="image/png")])]
    )
    projected = project_public_messages((message,))
    assert "data" not in projected[0]["parts"][0]["content"][0]  # type: ignore[index]
    assert projected[0]["parts"][0]["content"][0]["size"] == 5  # type: ignore[index]


def test_request_envelope_keeps_capability_visibility_inputs() -> None:
    envelope, raw = request_envelope(
        model_settings={"temperature": 0.2},
        parameters=ModelRequestParameters(
            deferred_capability_ids={"skill-b", "skill-a"},
            revealed_tool_names={"tool-b", "tool-a"},
            instruction_parts=[InstructionPart(content="system", dynamic=False)],
        ),
        streaming=True,
    )
    assert envelope["version"] == 1
    assert envelope["streaming"] is True
    parameters = envelope["parameters"]
    assert isinstance(parameters, Mapping)
    assert parameters["deferred_capability_ids"] == ["skill-a", "skill-b"]
    assert parameters["revealed_tool_names"] == ["tool-a", "tool-b"]
    instruction_parts = parameters["instruction_parts"]
    assert isinstance(instruction_parts, list) and instruction_parts
    assert isinstance(instruction_parts[0], Mapping)
    assert instruction_parts[0]["content"] == "system"
    assert b'"version":1' in raw


def test_model_identity_preserves_selection_route() -> None:
    model = TestModel()
    assert model_identity(model, route_id="tenant-alias") == {
        "route_id": "tenant-alias",
        "system": model.system,
        "model_name": model.model_name,
    }
    assert model_identity(model) == {
        "route_id": model.model_id,
        "system": model.system,
        "model_name": model.model_name,
    }


def test_cancelled_model_interaction_has_no_synthetic_error() -> None:
    interaction = _cancelled_interaction()
    assert interaction.status == "CANCELLED"
    assert interaction.error_code is None


@pytest.mark.asyncio
async def test_staging_interaction_identity_is_idempotent() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    interaction = _cancelled_interaction()
    store.stage_model_interaction(interaction)
    store.stage_model_interaction(interaction)
    assert await store.list_model_interactions(agent_run_id="run") == [interaction]
    with pytest.raises(AIError) as raised:
        store.stage_model_interaction(
            replace(
                interaction,
                status="FAILED",
                error_code=ErrorCode.MODEL_API_ERROR.value,
            )
        )
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_model_request_records_attach_files_call_identity() -> None:
    import hashlib

    body = b"image"
    digest = hashlib.sha256(body).hexdigest()
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    capture = AgentRunRecorder(store, execution_id="execution", agent_run_id="run")
    return_value = {
        "files": [
            {
                "path": "evidence.png",
                "media_type": "image/png",
                "size": len(body),
                "sha256": digest,
            }
        ]
    }
    result = bind_tool_return_attachments(
        "attach_files",
        "call-1",
        ToolReturn(
            return_value=return_value,
            content=[BinaryContent(body, media_type="image/png")],
        ),
    )
    assert isinstance(result, ToolReturn)
    assert result.content is not None and not isinstance(result.content, str)
    message = ModelRequest(
        parts=[
            ToolReturnPart(
                "attach_files",
                return_value,
                tool_call_id="call-1",
            ),
            UserPromptPart(result.content),
        ]
    )
    journal = _journal()
    fact = journal.begin(1)
    capture.begin_model_interaction(
        fact,
        TestModel(),
        (message,),
        None,
        ModelRequestParameters(),
        False,
    )
    capture.prepare_model_interaction(
        fact,
        TestModel(),
        (message,),
        None,
        ModelRequestParameters(),
        False,
    )
    finished = journal.finish(fact.model_request_seq, status="SUCCEEDED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=ModelResponse(parts=[TextPart("done")]),
        status="SUCCEEDED",
        error_code=None,
        duration_ns=1,
        usage=None,
    )

    interaction = (await store.list_model_interactions(agent_run_id="run"))[0]
    assert [value["fact"] for value in interaction.attachments] == [
        "accepted",
        "included_in_request",
    ]
    assert interaction.attachments[0]["attachment_id"] == (
        interaction.attachments[1]["attachment_id"]
    )
    assert all(value["call_id"] == "call-1" for value in interaction.attachments)
    assert all(
        value["input_identifier"] is None for value in interaction.attachments
    )
    assert interaction.attachments[1]["digest"] == digest


@pytest.mark.asyncio
async def test_model_request_preserves_duplicate_initial_attachment_identity() -> None:
    body = BinaryContent(b"same", media_type="image/png")
    accepted = input_attachment_views((body, body))
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    capture = AgentRunRecorder(
        store,
        execution_id="execution",
        agent_run_id="run",
        initial_attachments=accepted,
    )
    message = ModelRequest(parts=[UserPromptPart([body, body])])
    journal = _journal()
    fact = journal.begin(1)
    capture.begin_model_interaction(
        fact,
        TestModel(),
        (message,),
        None,
        ModelRequestParameters(),
        False,
    )
    capture.prepare_model_interaction(
        fact,
        TestModel(),
        (message,),
        None,
        ModelRequestParameters(),
        False,
    )
    finished = journal.finish(fact.model_request_seq, status="SUCCEEDED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=ModelResponse(parts=[TextPart("done")]),
        status="SUCCEEDED",
        error_code=None,
        duration_ns=1,
        usage=None,
    )

    interaction = (await store.list_model_interactions(agent_run_id="run"))[0]
    included = interaction.attachments
    assert len(included) == 2
    assert all(value["fact"] == "included_in_request" for value in included)
    assert [value["attachment_id"] for value in included] == [
        accepted[0]["attachment_id"],
        accepted[1]["attachment_id"],
    ]
    assert included[0]["attachment_id"] != included[1]["attachment_id"]


@pytest.mark.asyncio
async def test_model_request_preserves_input_attachment_identifiers() -> None:
    first = BinaryContent(
        b"same",
        media_type="image/png",
        identifier="input-a",
    )
    second = BinaryContent(
        b"same",
        media_type="image/png",
        identifier="input-b",
    )
    accepted = input_attachment_views((first, second))
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    capture = AgentRunRecorder(
        store,
        execution_id="execution",
        agent_run_id="run",
        initial_attachments=accepted,
    )
    message = ModelRequest(parts=[UserPromptPart([first, second])])
    journal = _journal()
    fact = journal.begin(1)
    capture.begin_model_interaction(
        fact,
        TestModel(),
        (message,),
        None,
        ModelRequestParameters(),
        False,
    )
    capture.prepare_model_interaction(
        fact,
        TestModel(),
        (message,),
        None,
        ModelRequestParameters(),
        False,
    )
    finished = journal.finish(fact.model_request_seq, status="SUCCEEDED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=ModelResponse(parts=[TextPart("done")]),
        status="SUCCEEDED",
        error_code=None,
        duration_ns=1,
        usage=None,
    )

    interaction = (await store.list_model_interactions(agent_run_id="run"))[0]
    included = interaction.attachments
    assert [value["input_identifier"] for value in accepted] == [
        "input-a",
        "input-b",
    ]
    assert [value["input_identifier"] for value in included] == [
        "input-a",
        "input-b",
    ]


@pytest.mark.asyncio
async def test_success_request_does_not_stage_full_message_payloads() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    capture = AgentRunRecorder(store, execution_id="execution", agent_run_id="run")
    message = ModelRequest(parts=[UserPromptPart("hello")])
    journal = _journal()
    fact = journal.begin(1)
    capture.append_transcript_message(message)
    capture.begin_model_interaction(
        fact, TestModel(), (message,), None, ModelRequestParameters(), False, "alias"
    )
    capture.prepare_model_interaction(
        fact, TestModel(), (message,), None, ModelRequestParameters(), False, "alias"
    )
    assert len(store._payloads["run"]) == 1
    finished = journal.finish(fact.model_request_seq, status="SUCCEEDED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=ModelResponse(parts=[TextPart("done")]),
        status="SUCCEEDED",
        error_code=None,
        duration_ns=1,
        usage=None,
    )
    staged = await store.list_model_interactions(agent_run_id="run")
    assert len(staged) == 1
    assert all(
        isinstance(item, StagedContextSpan)
        for item in staged[0].request_context.items  # type: ignore[union-attr]
    )
    assert staged[0].response_context is not None  # type: ignore[union-attr]
    assert all(
        isinstance(item, StagedContextSpan)
        for item in staged[0].response_context.items  # type: ignore[union-attr]
    )
    assert staged[0].response_context.items == (StagedContextSpan(1, 2),)
    assert len(store._payloads["run"]) == 1


@pytest.mark.asyncio
async def test_failed_request_inlines_context_only_after_failure() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    capture = AgentRunRecorder(store, execution_id="execution", agent_run_id="run")
    message = ModelRequest(parts=[UserPromptPart("hello")])
    journal = _journal()
    fact = journal.begin(1)
    capture.append_transcript_message(message)
    capture.begin_model_interaction(
        fact, TestModel(), (message,), None, ModelRequestParameters(), False
    )
    capture.prepare_model_interaction(
        fact, TestModel(), (message,), None, ModelRequestParameters(), False
    )
    assert len(store._payloads["run"]) == 1
    finished = journal.finish(fact.model_request_seq, status="FAILED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=None,
        status="FAILED",
        error_code=ErrorCode.MODEL_API_ERROR.value,
        duration_ns=1,
        usage=None,
    )
    staged = await store.list_model_interactions(agent_run_id="run")
    request = staged[0].request_context  # type: ignore[union-attr]
    assert all(isinstance(item, StagedContextSpan) for item in request.items)
    assert len(store._payloads["run"]) == 1


@pytest.mark.asyncio
async def test_interaction_capture_is_immutable_after_sdk_object_mutation() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    capture = AgentRunRecorder(store, execution_id="execution", agent_run_id="run")
    await capture.register_agent_run(AgentRunRecord("run"))
    business = {"timestamp": "before", "nested": {"value": 1}}
    request = ModelRequest(
        parts=[
            UserPromptPart("hello"),
            ToolReturnPart("tool", business, tool_call_id="call-1"),
        ],
        instructions="before",
    )
    capture.append_transcript_message(request)
    journal = _journal()
    fact = journal.begin(1)
    capture.begin_model_interaction(
        fact,
        TestModel(),
        (request,),
        None,
        ModelRequestParameters(),
        False,
    )
    capture.prepare_model_interaction(
        fact,
        TestModel(),
        (request,),
        None,
        ModelRequestParameters(),
        False,
    )

    request.instructions = "after"
    business["timestamp"] = "after"
    business["nested"]["value"] = 2  # type: ignore[index]
    request.parts = [UserPromptPart("mutated")]
    response = ModelResponse(parts=[TextPart("done")])
    finished = journal.finish(fact.model_request_seq, status="SUCCEEDED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=response,
        status="SUCCEEDED",
        error_code=None,
        duration_ns=1,
        usage=None,
    )
    response.parts = [TextPart("mutated response")]
    response.usage.output_tokens = 99
    await capture.record_model_event(
        finished, phase="completed", response=response, include_observation=False,
    )
    event, = await store.list_events(agent_run_id="run")
    assert event.metadata[MODEL_USAGE_OUTPUT_METADATA_KEY] == "0"
    assert len(capture.transcript_messages()) == 2

    frozen_request = capture.transcript_messages()[0]
    assert isinstance(frozen_request, ModelRequest)
    assert frozen_request.instructions == "before"
    assert frozen_request.parts[0].content == "hello"  # type: ignore[attr-defined]
    frozen_tool = frozen_request.parts[1]
    assert isinstance(frozen_tool, ToolReturnPart)
    assert frozen_tool.content == {
        "timestamp": "before",
        "nested": {"value": 1},
    }

    interaction = (await store.list_model_interactions(agent_run_id="run"))[0]
    assert interaction.response_context is not None  # type: ignore[union-attr]
    response_item = interaction.response_context.items[0]  # type: ignore[union-attr]
    assert response_item == StagedContextSpan(1, 2)
    frozen_response = capture.transcript_messages()[response_item.start:response_item.end]
    assert frozen_response[0].parts[0].content == "done"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_parent_tool_result_round_trip_materializes_two_model_requests() -> None:
    state = Persistence(PersistenceStorage.in_memory())
    await state.initialize(namespace="interaction-tool-roundtrip", tenant_id="tenant")
    from .test_step_projection import _execution
    await state.execution.executions.create_execution(_execution())
    try:
        capture = AgentRunRecorder(
            state.run_store,
            execution_id="execution",
            agent_run_id="run",
        )
        await capture.register_agent_run(
            AgentRunRecord(
                "run",
                agent_conversation_id="conversation",
                agent_id="parent",
            )
        )
        journal = ModelRequestJournal(
            source_namespace="interaction-tool-roundtrip",
            tenant_id="tenant",
            execution_id="execution",
            agent_run_id="run",
        )

        first_request = ModelRequest(
            parts=[UserPromptPart("start")],
            conversation_id="conversation",
        )
        capture.append_transcript_message(first_request)
        first_fact = journal.begin(1)
        capture.begin_model_interaction(
            first_fact,
            TestModel(),
            (first_request,),
            None,
            ModelRequestParameters(),
            False,
        )
        capture.prepare_model_interaction(
            first_fact,
            TestModel(),
            (first_request,),
            None,
            ModelRequestParameters(),
            False,
        )
        first_response = ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name="delegate_task",
                    args={"id": "child", "task": "work"},
                    tool_call_id="call-1",
                )
            ],
            conversation_id="conversation",
        )
        first_finished = journal.finish(
            first_fact.model_request_seq,
            status="SUCCEEDED",
        )
        capture.finish_model_interaction(
            first_finished,
            model=TestModel(),
            response=first_response,
            status="SUCCEEDED",
            error_code=None,
            duration_ns=1,
            usage=None,
        )
        await capture.record_model_event(
            first_finished, phase="completed", response=first_response, include_observation=False,
        )

        tool_result = ModelRequest(
            parts=[
                ToolReturnPart(
                    "delegate_task",
                    {"status": "ok", "result": "child done"},
                    tool_call_id="call-1",
                )
            ],
            conversation_id="conversation",
        )
        capture.append_transcript_message(tool_result)
        second_fact = journal.begin(2)
        capture.begin_model_interaction(
            second_fact,
            TestModel(),
            capture.transcript_messages(),
            None,
            ModelRequestParameters(),
            False,
        )
        capture.prepare_model_interaction(
            second_fact,
            TestModel(),
            capture.transcript_messages(),
            None,
            ModelRequestParameters(),
            False,
        )
        second_response = ModelResponse(
            parts=[TextPart("final")],
            conversation_id="conversation",
        )
        second_finished = journal.finish(
            second_fact.model_request_seq,
            status="SUCCEEDED",
        )
        capture.finish_model_interaction(
            second_finished,
            model=TestModel(),
            response=second_response,
            status="SUCCEEDED",
            error_code=None,
            duration_ns=1,
            usage=None,
        )
        await capture.record_model_event(
            second_finished, phase="completed", response=second_response, include_observation=False,
        )
        await capture.save_checkpoint(
            AgentRunCheckpoint(
                agent_run_id="run",
                step_index=2,
                messages=list(capture.transcript_messages()),
                agent_conversation_id="conversation",
                agent_id="parent",
                state="complete",
                transcript_message_count_before=0,
            )
        )

        await state.run_store.flush_execution_projection("run", execution_id="execution")
        archive = state.run_store.read_store(PersistenceDomain.TRACE)
        interactions = await archive.list_model_interactions(agent_run_id="run")
        assert [value.model_request_seq for value in interactions] == [1, 2]
        resolved = await archive.resolve_model_interactions(interactions)
        second_request, second_resolved_response, _envelope, client_requests, stream_responses = resolved[1]
        assert stream_responses is None
        assert client_requests is None
        assert len(second_request) == 3
        assert isinstance(second_request[-1], ModelRequest)
        part = second_request[-1].parts[0]
        assert isinstance(part, ToolReturnPart)
        assert part.tool_name == "delegate_task"
        assert part.tool_call_id == "call-1"
        assert part.content == {"status": "ok", "result": "child done"}
        assert second_resolved_response is not None
        assert second_resolved_response[0].parts[0].content == "final"  # type: ignore[attr-defined]
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_compaction_request_uses_explicit_source_not_stale_projection() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("run"))
    capture = AgentRunRecorder(store, execution_id="execution", agent_run_id="run")
    stale_source = (ModelRequest(parts=[UserPromptPart("stale")]),)
    capture.remember_context_projection(
        stale_source,
        (ModelRequest(parts=[UserPromptPart("stale projected")]),),
    )
    source = (
        ModelRequest(parts=[UserPromptPart("keep")]),
        ModelRequest(parts=[UserPromptPart("replace")]),
    )
    synthetic = ModelRequest(parts=[UserPromptPart("summarize")])
    capture.append_transcript_message(source[0])
    journal = _journal()
    fact = journal.begin(2, purpose="compaction")
    capture.begin_model_interaction(
        fact,
        TestModel(),
        (source[0], synthetic),
        None,
        ModelRequestParameters(),
        False,
        source_messages=source,
    )
    capture.prepare_model_interaction(
        fact,
        TestModel(),
        (source[0], synthetic),
        None,
        ModelRequestParameters(),
        False,
        source_messages=source,
    )
    finished = journal.finish(fact.model_request_seq, status="SUCCEEDED")
    capture.finish_model_interaction(
        finished,
        model=TestModel(),
        response=ModelResponse(parts=[TextPart("summary")]),
        status="SUCCEEDED",
        error_code=None,
        duration_ns=1,
        usage=None,
    )
    interaction = (await store.list_model_interactions(agent_run_id="run"))[0]
    request = interaction.request_context  # type: ignore[union-attr]
    assert isinstance(request.items[0], StagedContextSpan)
    assert request.items[0] == StagedContextSpan(0, 1)
    assert isinstance(request.items[1], StagedContextInline)


async def _assert_public_interaction(runtime: Runtime[object]) -> None:
    execution = await runtime.agents.get("default").start("hello")
    result = (await execution.wait()).result
    page = await execution.model_interactions(include_content=True)
    assert result.status == "SUCCEEDED"
    assert len(page.items) == 1
    assert page.items[0].purpose == "agent"
    assert page.items[0].status == "SUCCEEDED"
    assert page.items[0].request["messages"]
    assert page.items[0].response is not None


@pytest.mark.asyncio
async def test_execution_model_interactions_are_durable_and_public() -> None:
    async with Persistence.open('default', storage=PersistenceStorage.in_memory()) as persistence_813, Runtime.open(persistence=persistence_813, features=model_features(_TextModels(), _agent_group())) as runtime:
        await _assert_public_interaction(runtime)


@pytest.mark.asyncio
async def test_execution_model_interactions_support_volatile_memory_state() -> None:
    async with Persistence.open('default', storage=PersistenceStorage.in_memory()) as persistence_823, Runtime.open(persistence=persistence_823, features=model_features(_TextModels(), _agent_group())) as runtime:
        await _assert_public_interaction(runtime)


@pytest.mark.asyncio
async def test_preparation_failure_retains_admission_without_provider_input() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    capture = AgentRunRecorder(store, execution_id="execution", agent_run_id="run")
    await capture.register_agent_run(AgentRunRecord("run"))
    journal = _journal()
    fact = journal.begin(1)
    capture.begin_model_interaction(
        fact, TestModel(), (ModelRequest(parts=[UserPromptPart("hello")]),),
        None, ModelRequestParameters(), False,
    )
    admitted = (await store.list_model_interactions(agent_run_id="run"))[0]
    assert admitted.status == "RUNNING"
    assert admitted.request_context is None
    assert admitted.request_envelope_digest is None
    finished = journal.finish(fact.model_request_seq, status="FAILED")
    capture.finish_model_interaction(
        finished, model=TestModel(), response=None, status="FAILED",
        error_code=ErrorCode.REQUEST_FIELD_INVALID.value, duration_ns=1, usage=None,
    )
    failed = (await store.list_model_interactions(agent_run_id="run"))[0]
    assert failed.status == "FAILED"
    assert failed.request_context is None
    assert failed.request_envelope_digest is None
    assert failed.response_context is None
    await store.close()


def test_inline_trace_message_reuses_the_same_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    from linktools.ai.model.messages import decode_model_messages
    from linktools.ai.persistence import _model_interaction as interaction

    encoded = []
    original = interaction.encode_model_messages

    def measure(messages):
        raw = original(messages)
        encoded.append(raw)
        return raw

    monkeypatch.setattr(interaction, "encode_model_messages", measure)
    interned = []

    def intern(raw: bytes) -> tuple[str, int]:
        interned.append(raw)
        return f"{len(interned):064x}", len(raw)

    messages = (ModelRequest(parts=[UserPromptPart("one")]),
                ModelRequest(parts=[UserPromptPart("two")]))
    projection = build_context_projection((), messages, intern)
    assert len(projection.items) == len(messages)
    assert sum(map(len, encoded)) <= sum(map(len, interned))
    assert [message for raw in interned for message in decode_model_messages(raw)] == list(messages)


def test_trace_usage_preserves_sdk_counters_without_coercion() -> None:
    from pydantic_ai.usage import RequestUsage, RunUsage
    from linktools.ai.core import UsageMetrics
    from linktools.ai.runtime._trace_capture import _usage_metrics

    assert _usage_metrics(None) is None
    assert _usage_metrics(RequestUsage()) == UsageMetrics(model_requests=1)
    expected = UsageMetrics(model_requests=1, input_tokens=23, output_tokens=7,
                            cache_read_tokens=5, cache_write_tokens=3)
    for kind in (RequestUsage, RunUsage):
        usage = kind(input_tokens=23, output_tokens=7, cache_read_tokens=5, cache_write_tokens=3)
        assert _usage_metrics(usage) == expected
    with pytest.raises(ValueError):
        _usage_metrics(RequestUsage(input_tokens=True))
