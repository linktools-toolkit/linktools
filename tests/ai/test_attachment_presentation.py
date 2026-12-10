#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Attachment presentation changes model context, not the original Session or Trace."""

from pathlib import Path

import pytest
from pydantic_ai.messages import (
    BinaryContent, ModelMessage, ModelRequest, ModelResponse, TextContent, TextPart,
    ToolCallPart, ToolReturn, ToolReturnPart, UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo

from linktools.ai.capability import AgentContext, ReferencedInputsCapability, SessionCapability, TraceCapability
from linktools.ai.core import ExecutionStatus
from linktools.ai.model import ReferencedContent, model_input_content
from linktools.ai.model.messages import (
    decode_model_messages, encode_model_messages, project_provider_messages, project_transient_binary_content,
)
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.turns import SessionTurnKey
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _wait_for_committed, configure_execution, model_features
from ._sqlite_compat_probe import Authorization, Binding, OfflineModel
from .test_native_referenced_tool_delivery import _IMAGE, _SOURCE, _reference


def test_group_projection_preserves_canonical_receipts_and_independent_items() -> None:
    first = _reference().with_presentation(summary="first placeholder", companion_text=("first OCR",))
    second = _reference().with_presentation(summary="second placeholder", companion_text=("second OCR",))
    pending = [ModelRequest(parts=[
        UserPromptPart(["question", *first]),
        ToolReturnPart("read", [*second, {"independent": "keep"}, "unread region"], tool_call_id="read"),
    ])]
    canonical = encode_model_messages(pending)
    raw = decode_model_messages(canonical)
    assert encode_model_messages(raw) == canonical
    assert project_transient_binary_content(raw) == tuple(raw)
    request = project_provider_messages(raw)[0]
    assert request.parts[0].content[2] == "first OCR"
    assert request.parts[1].content[1] == "second OCR"

    consumed = project_transient_binary_content([*raw, ModelResponse(parts=[TextPart("done")])])
    parts = consumed[0].parts
    assert [item.content if isinstance(item, TextContent) else item for item in parts[0].content] == [
        "question", "first placeholder"]
    assert [item.content if isinstance(item, TextContent) else item for item in parts[1].content] == [
        "second placeholder", {"independent": "keep"}, "unread region"]
    assert parts[1].tool_call_id == "read"
    assert project_transient_binary_content(consumed) == consumed
    assert encode_model_messages(raw) == canonical


@pytest.mark.asyncio
async def test_session_and_tool_share_presentation_across_sqlite_reopen(tmp_path: Path) -> None:
    ref = _reference()
    ref.origin = None
    source_calls: list[str] = []
    reads: list[ReferencedContent] = []
    requests: list[tuple[list[bytes], str]] = []

    async def load(ctx: AgentContext[None], content: ReferencedContent) -> bytes:
        reads.append(content)
        return _IMAGE

    async def read(ctx: AgentContext[None]) -> ToolReturn:
        source_calls.append("read")
        return ToolReturn(return_value=[
            {"independent": "result"},
            *ref.with_presentation(summary="tool image summary", companion_text=["tool OCR"]),
        ])

    async def advance(ctx: AgentContext[None]) -> str:
        return "continue"

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        bodies, text = [], []
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                for item in model_input_content(part):
                    if isinstance(item, BinaryContent):
                        bodies.append(item.data)
                    else:
                        text.append(str(item))
        requests.append((bodies, " ".join(text)))
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart("read", {}, tool_call_id="read-once")])
        if len(requests) == 2:
            return ModelResponse(parts=[ToolCallPart("advance", {}, tool_call_id="advance-once")])
        return ModelResponse(parts=[TextPart("done")])

    group = RuntimeFeatures("attachment-presentation", defaults={"execution": {"retain_history": True}})
    configure_execution(group, retain_history=True)
    group.capability(SessionCapability(checkpoints=True), scope="runtime")
    group.capability(TraceCapability(), scope="runtime")
    group.capability(ReferencedInputsCapability(load), id=_SOURCE.id, revision=_SOURCE.revision, scope="agent")
    for tool in (read, advance):
        group.tool(tool, effect_policy="replay_safe")
    group.agent("default", model="default", allow_tools=("read", "advance"), allow_skills=(), allow_subagents=())
    models = Binding(OfflineModel(respond))
    models.contract = {**models.contract, "input_mime_types": ["image/png"]}
    features = model_features(models, group)
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")
    async with Persistence.open("attachment-presentation", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("fixture", principal=principal)
        turn = await runtime.sessions.start_turn(
            "fixture", ref.with_presentation(summary="caller image summary", companion_text=["caller OCR"]),
            agent="default", principal=principal, idempotency_key="first",
        )
        assert (await turn.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
        turn_id = turn.key.turn_id
        await _wait_for_committed(
            lambda: runtime.history.turn_trace("fixture", turn_id, principal=principal),
            lambda trace: any(item.payload.get("tool_call_id") == "read-once" for item in trace.items),
        )
    assert [bodies for bodies, text in requests] == [[_IMAGE], [_IMAGE], []]
    assert "caller OCR" in requests[0][1]
    assert "caller image summary" in requests[1][1] and "caller OCR" not in requests[1][1]
    assert "tool OCR" in requests[1][1] and "tool image summary" not in requests[1][1]
    async with Persistence.open("attachment-presentation", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        original = await persistence.session_turns.get_history_turn(
            SessionTurnKey("fixture", turn_id), lineage=(), include_authority=True,
        )
        part = next(part for message in original["messages"] if isinstance(message, ModelRequest)
                    for part in message.parts if isinstance(part, ToolReturnPart) and part.tool_call_id == "read-once")
        source = next(item for item in part.content if isinstance(item, ReferencedContent))
        assert source.origin.tool_call_id == "read-once"
        assert any(isinstance(item, TextContent) and item.content == "tool OCR" for item in part.content)
        trace = await runtime.history.turn_trace("fixture", turn_id, principal=principal)
        assert any(item.payload.get("tool_call_id") == "read-once" for item in trace.items)
        turn = await runtime.sessions.start_turn(
            "fixture", "Continue", agent="default", principal=principal, idempotency_key="second",
        )
        assert (await turn.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
    for bodies, text in requests[2:]:
        assert not bodies and "caller image summary" in text and "tool image summary" in text
        assert "caller OCR" not in text and "tool OCR" not in text and "independent" in text
    assert len(requests) == 4 and len(reads) == 2 and source_calls == ["read"]
