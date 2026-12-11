#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Attachment consent and retention through successful native tool receipts."""

from pathlib import Path

import pytest
from pydantic_ai.messages import (
    BinaryContent, ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturn, ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo

from linktools.ai.capability import AgentContext, ReferencedInputsCapability, SessionCapability, TraceCapability
from linktools.ai.core import ExecutionStatus
from linktools.ai.model import AttachmentScope, ReferencedContent, model_input_content
from linktools.ai.model.messages import (
    decode_model_messages, encode_model_messages, seal_attachment_completion, split_attachment_completion,
)
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import configure_execution, model_features
from ._sqlite_compat_probe import Authorization, Binding, OfflineModel
from .test_native_referenced_tool_delivery import _IMAGE, _SOURCE, _reference


def _media(name: str, group: str) -> list[object]:
    source = _reference()
    source.origin = None
    source.identifier = name
    return source.with_presentation(summary=f"Summary: {name}", group=group)


@pytest.mark.asyncio
@pytest.mark.parametrize("separate_content", (False, True))
async def test_successful_completion_drops_only_preexisting_group_from_reuse(
    tmp_path: Path, separate_content: bool,
) -> None:
    reads: list[str | None] = []
    provider_images: list[int] = []
    checked: list[tuple[str | None, ...]] = []

    async def load(ctx: AgentContext[None], item: ReferencedContent) -> bytes:
        reads.append(item.identifier)
        return _IMAGE

    async def read_initial(ctx: AgentContext[None]) -> ToolReturn:
        return ToolReturn(return_value=[
            *_media("before", "group-a"), *_media("unrelated", "group-b"),
        ])

    async def save(ctx: AgentContext[None]) -> ToolReturn:
        assert tuple(ref.identifier for ref in ctx.attachments.recent_references) == ("unrelated", "before")
        return ctx.attachments.close_reuse_group("group-a", result={"saved": True})

    async def read_later(ctx: AgentContext[None]) -> ToolReturn:
        parts = _media("after", "group-a")
        if separate_content:
            return ToolReturn(return_value={"page": 1}, content=parts)
        return ToolReturn(return_value=parts)

    async def inspect(ctx: AgentContext[None]) -> str:
        checked.append(tuple(ref.identifier for ref in ctx.attachments.recent_references))
        return "checked"

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        images = [item for message in messages if isinstance(message, ModelRequest) for part in message.parts
                  for item in model_input_content(part) if isinstance(item, BinaryContent)]
        provider_images.append(len(images))
        if len(provider_images) == 1:
            return ModelResponse(parts=[ToolCallPart("read_initial", {}, "read-initial")])
        if len(provider_images) == 2:
            return ModelResponse(parts=[ToolCallPart("save", {}, "save-once"),
                                        ToolCallPart("read_later", {}, "read-next")])
        if len(provider_images) == 3:
            return ModelResponse(parts=[ToolCallPart("inspect", {}, "inspect-reuse")])
        if len(provider_images) == 5:
            return ModelResponse(parts=[ToolCallPart("inspect", {}, "inspect-new-turn")])
        return ModelResponse(parts=[TextPart("done")])

    group = RuntimeFeatures("attachment-scope", defaults={"execution": {"retain_history": True}})
    configure_execution(group, retain_history=True)
    group.capability(SessionCapability(checkpoints=True), scope="runtime")
    group.capability(TraceCapability(), scope="runtime")
    group.capability(ReferencedInputsCapability(load), id=_SOURCE.id, revision=_SOURCE.revision, scope="agent")
    for tool in (read_initial, save, read_later, inspect):
        group.tool(tool, effect_policy="replay_safe")
    group.agent("default", allow_tools=("read_initial", "save", "read_later", "inspect"),
                allow_skills=(), allow_subagents=())
    binding = Binding(OfflineModel(respond))
    binding.contract = {**binding.contract, "input_mime_types": ["image/png"]}
    features = model_features(binding, group)
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")
    async with Persistence.open("attachment-scope", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("fixture", principal=principal)
        turn = await runtime.sessions.start_turn("fixture", "Inspect", agent="default", principal=principal, idempotency_key="first")
        result = await turn.wait_final(timeout_seconds=10)
        assert result.status is ExecutionStatus.SUCCEEDED, result

    async with Persistence.open("attachment-scope", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        turn = await runtime.sessions.start_turn("fixture", "New turn", agent="default", principal=principal, idempotency_key="second")
        result = await turn.wait_final(timeout_seconds=10)
        assert result.status is ExecutionStatus.SUCCEEDED, result

    assert checked == [("after", "unrelated"), ()]
    assert reads == ["before", "unrelated", "after"]
    assert provider_images == [0, 2, 1, 0, 0, 0]


def test_cold_split_tool_batch_preserves_new_siblings_of_a_group_completion() -> None:
    before, unrelated, after = (
        _reference().with_presentation(summary=name, group=group)[0]
        for name, group in (("before", "group-a"), ("unrelated", "group-b"), ("after", "group-a"))
    )
    scope = AttachmentScope("run", tool_call_id="save-once", tool_name="save")
    value, intent = split_attachment_completion(scope.close_reuse_group("group-a", result={"saved": True}))
    sealed = seal_attachment_completion(
        value, intent, execution_id="run", tool_call_id="save-once", tool_name="save",
    )
    history = [
        ModelRequest(parts=[ToolReturnPart("read", [before, unrelated], tool_call_id="older")]),
        ModelResponse(parts=[ToolCallPart("read", {}, "new"), ToolCallPart("save", {}, "save-once")]),
        ModelRequest(parts=[ToolReturnPart("read", [after], tool_call_id="new")]),
        ModelRequest(parts=[ToolReturnPart("save", sealed.return_value, metadata=sealed.metadata, tool_call_id="save-once")]),
        ModelResponse(parts=[TextPart("done")]),
    ]
    cold = decode_model_messages(encode_model_messages(history))
    recent = AttachmentScope("run", _messages=cold, _frontier=len(cold)).recent_references
    assert tuple(ref.retirement_summary for ref in recent) == ("after", "unrelated")
