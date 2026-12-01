#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tool metadata need not encode the already accepted attachment again."""

import hashlib
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.capability import AgentContext, SessionCapability
from linktools.ai.core import ExecutionStatus
from linktools.ai.inputs import ExecutionInputMaterializer
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._sqlite_compat_probe import Authorization, Binding, OfflineModel


@pytest.mark.asyncio
async def test_native_session_does_not_recapture_attachment_for_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b"test attachment" * 1000
    count = 0
    capture = ExecutionInputMaterializer.capture

    def counted_capture(self, value):
        nonlocal count
        count += 1
        return capture(self, value)

    monkeypatch.setattr(ExecutionInputMaterializer, "capture", counted_capture)

    async def inspect_input(context: AgentContext[None]) -> str:
        view = context.original_input
        assert view is not None
        expected_digest = hashlib.sha256(body).hexdigest()
        assert view["prompt"]["items"][0] == {"kind": "text", "text": "Describe this"}
        attachment, = view["attachments"]
        assert (attachment["digest"], attachment["size"], attachment["media_type"]) == (
            expected_digest, len(body), "image/png",
        )
        return "checked"

    async def model(messages, _info):
        if returns := [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]:
            assert returns[-1].content == "checked"
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart("inspect_input", {}, tool_call_id="inspect")])

    features = RuntimeFeatures("native-input-view")
    binding = Binding(OfflineModel(model))
    binding.contract = {**binding.contract, "input_mime_types": ["image/png"]}
    features.model("default", binding)
    features.capability(SessionCapability(checkpoints=True), scope="runtime")
    features.tool(inspect_input)
    features.agent("default", model="default", allow_tools=("inspect_input",), allow_skills=(), allow_subagents=())
    async with (
        Persistence.open("native-input-view", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as state,
        Runtime.open(persistence=state, features=features, authorization=Authorization()) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal, idempotency_key="create")
        turn = await runtime.sessions.start_turn(
            "session", ["Describe this", BinaryContent(body, media_type="image/png")],
            agent="default", principal=principal, idempotency_key="send",
        )
        final = await turn.wait_final(timeout_seconds=10)
        assert final.status is ExecutionStatus.SUCCEEDED
        assert final.view["output"] == {"text": "done"}
    assert count == 1
