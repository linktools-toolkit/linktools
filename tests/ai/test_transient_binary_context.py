#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Transient BinaryContent projection contracts."""

import json

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    UserPromptPart,
)

from linktools.ai.runtime._agent_run_recorder import AgentRunRecorder
from linktools.ai.model.messages import binary_content_usage, project_transient_binary_content
from linktools.ai.persistence._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
)
from linktools.ai.persistence.runs import StagingAgentRunStore


def _request(name: str, body: bytes) -> ModelRequest:
    return ModelRequest(
        parts=[
            UserPromptPart(
                content=[
                    f"Workspace file: {name}",
                    BinaryContent(body, media_type="image/png", identifier=name),
                ]
            )
        ]
    )


def test_pending_binary_is_kept_until_complete_model_response() -> None:
    request = _request("a.png", b"image")
    interrupted = ModelResponse(parts=[TextPart("partial")], state="interrupted")

    pending = project_transient_binary_content((request,))
    interrupted_projection = project_transient_binary_content((request, interrupted))

    assert pending == (request,)
    assert interrupted_projection == (request, interrupted)
    assert binary_content_usage(pending) == (1, 5)


def test_consumed_binary_is_removed_without_mutating_raw_transcript() -> None:
    request = _request("a.png", b"image")
    response = ModelResponse(parts=[TextPart("done")])
    raw: tuple[ModelMessage, ...] = (request, response)

    projected = project_transient_binary_content(raw)

    assert projected != raw
    assert binary_content_usage(projected) == (0, 0)
    assert binary_content_usage(raw) == (1, 5)
    projected_request = projected[0]
    assert isinstance(projected_request, ModelRequest)
    content = projected_request.parts[0].content  # type: ignore[attr-defined]
    assert "Workspace file: a.png" in content
    metadata = next(item for item in content if isinstance(item, TextContent))
    assert json.loads(metadata.content) == {
        "attachment": "a.png", "size": 5, "mime_type": "image/png",
    }
    assert not any(
        isinstance(item, str) and "identifier=" in item
        for item in content
    )


def test_only_binary_after_latest_complete_response_remains_pending() -> None:
    first = _request("old.png", b"old")
    response = ModelResponse(parts=[TextPart("done")])
    second = _request("new.png", b"new")

    projected = project_transient_binary_content((first, response, second))

    assert binary_content_usage(projected) == (1, 3)
    assert binary_content_usage((first, response, second)) == (2, 6)


def test_checkpoint_context_projects_consumed_binary_even_without_compaction() -> None:
    capture = AgentRunRecorder(
        object(),  # type: ignore[arg-type]
        execution_id="execution",
        agent_run_id="run",
    )
    request = _request("a.png", b"image")
    response = ModelResponse(parts=[TextPart("done")])
    raw = [request, response]

    context = capture.checkpoint_context(raw)[0]

    assert context is not None
    assert binary_content_usage(context) == (0, 0)
    assert binary_content_usage(raw) == (1, 5)


def test_checkpoint_context_composes_compaction_with_pending_binary() -> None:
    capture = AgentRunRecorder(
        object(),  # type: ignore[arg-type]
        execution_id="execution",
        agent_run_id="run",
    )
    consumed_request = _request("old.png", b"old")
    consumed_response = ModelResponse(parts=[TextPart("done")])
    source = (consumed_request, consumed_response)
    summary = ModelRequest(parts=[UserPromptPart(content="summary")])
    capture.remember_context_projection(source, (summary,))
    pending = _request("new.png", b"new")

    context = capture.checkpoint_context((*source, pending))[0]

    assert context is not None
    assert context[0] == summary
    assert isinstance(context[-1], ModelRequest)
    assert "new.png" in str(context[-1])
    assert binary_content_usage(context) == (1, 3)


@pytest.mark.asyncio
async def test_checkpoint_recovery_keeps_pending_and_drops_consumed_binary() -> None:
    store = StagingAgentRunStore()
    await store.initialize()
    await store.register_agent_run(AgentRunRecord("pending"))
    await store.register_agent_run(AgentRunRecord("consumed"))
    pending_capture = AgentRunRecorder(
        store,
        execution_id=None,
        agent_run_id="pending",
    )
    consumed_capture = AgentRunRecorder(
        store,
        execution_id=None,
        agent_run_id="consumed",
    )
    pending_request = _request("pending.png", b"pending")
    consumed_request = _request("consumed.png", b"consumed")
    consumed_response = ModelResponse(parts=[TextPart("done")])

    await store.save_checkpoint(
        AgentRunCheckpoint(
            agent_run_id="pending",
            step_index=1,
            messages=[pending_request],
            context_messages=pending_capture.checkpoint_context([pending_request])[0],
            transcript_message_count_before=0,
        )
    )
    consumed_raw = [consumed_request, consumed_response]
    await store.save_checkpoint(
        AgentRunCheckpoint(
            agent_run_id="consumed",
            step_index=1,
            messages=consumed_raw,
            context_messages=consumed_capture.checkpoint_context(consumed_raw)[0],
            transcript_message_count_before=0,
        )
    )

    pending = await store.load_loaded_model_context(owner_id="pending")
    consumed = await store.load_loaded_model_context(owner_id="consumed")

    assert binary_content_usage(pending.model_messages()) == (1, 7)
    assert binary_content_usage(consumed.model_messages()) == (0, 0)


def test_checkpoint_does_not_copy_pending_binary_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    from linktools.ai.runtime import _run_context

    body = b"fixture" * 32768
    capture = AgentRunRecorder(object(), execution_id="execution", agent_run_id="run")  # type: ignore[arg-type]
    pending = _request("pending.png", body)
    binary_bytes = 0
    freeze = _run_context.freeze_model_messages

    def measured(messages):
        nonlocal binary_bytes
        binary_bytes += binary_content_usage(messages)[1]
        return freeze(messages)

    monkeypatch.setattr(_run_context, "freeze_model_messages", measured)
    context, index = capture.checkpoint_context([], pending=pending)
    assert index == 0 and binary_content_usage(context) == (1, len(body))
    assert binary_bytes == len(body)
    pending.parts.clear()
    assert binary_content_usage(context) == (1, len(body))
