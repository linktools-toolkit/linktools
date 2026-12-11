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
        return ctx.attachments.complete_group("group-a", result={"saved": True})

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
    value, intent = split_attachment_completion(scope.complete_group("group-a", result={"saved": True}))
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


@pytest.mark.asyncio
@pytest.mark.parametrize("complete", (False, True))
async def test_tool_result_completion_only_retires_earlier_media_in_later_requests(
    tmp_path: Path, complete: bool,
) -> None:
    from linktools.ai.capability import ToolResultsCapability

    payloads: list[list[object]] = []
    saves: list[str] = []

    def media(name: str, group: str) -> list[object]:
        ref = _reference()
        ref.origin = None
        return ref.with_presentation(
            summary=f"summary:{name}", companion_text=(f"ocr:{name}",),
            group=group, retire_on="group_completion",
        )

    async def load(ctx: AgentContext[None], item: ReferencedContent) -> bytes:
        return _IMAGE

    async def read(ctx: AgentContext[None]) -> ToolReturn:
        return ToolReturn(
            return_value="independent-old",
            content=[*media("before", "a"), *media("unrelated", "b")],
        )

    async def read_new(ctx: AgentContext[None]) -> ToolReturn:
        return ToolReturn(return_value="independent-new", content=media("new", "a"))

    async def save(ctx: AgentContext[None]) -> dict[str, bool]:
        saves.append("save")
        return {"saved": complete}

    class ResultHook(ToolResultsCapability[None]):
        async def process_tool_result(self, context, tool, arguments, result):
            if tool.name == "save" and result["saved"]:
                return context.attachments.complete_group("a", result=result)
            return result

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        payloads.append([
            item for message in messages if isinstance(message, ModelRequest)
            for part in message.parts for item in model_input_content(part)
        ])
        if len(payloads) == 1:
            return ModelResponse(parts=[ToolCallPart("read", {}, "old")])
        if len(payloads) == 2:
            return ModelResponse(parts=[
                ToolCallPart("save", {}, "save"), ToolCallPart("read_new", {}, "new"),
            ])
        return ModelResponse(parts=[TextPart("done")])

    group = RuntimeFeatures("attachment-result-retirement", defaults={"execution": {"retain_history": True}})
    configure_execution(group, retain_history=True)
    group.capability(SessionCapability(checkpoints=True), scope="runtime")
    group.capability(TraceCapability(), scope="runtime")
    group.capability(ReferencedInputsCapability(load), id=_SOURCE.id, revision=_SOURCE.revision, scope="agent")
    group.capability(ResultHook(), id="material-result", scope="agent")
    for tool in (read, save, read_new):
        group.tool(tool, effect_policy="replay_safe")
    group.agent("default", allow_tools=("read", "save", "read_new"), allow_subagents=(), allow_skills=())
    binding = Binding(OfflineModel(respond))
    binding.contract = {**binding.contract, "input_mime_types": ["image/png"]}
    features = model_features(binding, group)
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")
    async with Persistence.open("attachment-result-retirement", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("fixture", principal=principal)
        turn = await runtime.sessions.start_turn("fixture", "Inspect", agent="default", principal=principal,
                                                 idempotency_key="first")
        result = await turn.wait_final(timeout_seconds=10)
        assert result.status is ExecutionStatus.SUCCEEDED, result

    async with Persistence.open("attachment-result-retirement", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        turn = await runtime.sessions.start_turn("fixture", "Next turn", agent="default", principal=principal,
                                                 idempotency_key="second")
        assert (await turn.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED

    assert saves == ["save"]
    assert [sum(isinstance(item, BinaryContent) for item in payload) for payload in payloads] == (
        [0, 2, 2, 0] if complete else [0, 2, 3, 0]
    )
    assert "ocr:before" in payloads[1]
    assert ("ocr:before" in payloads[2]) is not complete
    assert (any(getattr(item, "content", None) == "summary:before" or item == "summary:before"
                for item in payloads[2])) is complete
    assert "ocr:new" in payloads[2] and "ocr:unrelated" in payloads[2]
    assert "independent-old" in payloads[2] and "independent-new" in payloads[2]


@pytest.mark.asyncio
async def test_reopened_cutoff_keeps_the_admitted_group_projection_and_new_media() -> None:
    from pydantic_ai import RunContext, RunUsage
    from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
    from pydantic_ai.models.test import TestModel

    from linktools.ai.model.messages import OUTPUT_LIMIT_CORRECTION_METADATA_KEY
    from linktools.ai.runtime._compaction import CompactionCapability
    from linktools.ai.runtime._output_limit import MODEL_OUTPUT_LIMIT_REASON
    from linktools.ai.core import PromptLimits

    original = _reference().with_presentation(summary="old", group="a", retire_on="group_completion")
    current = _reference().with_presentation(summary="new", group="a", retire_on="group_completion")
    scope = AttachmentScope("run", tool_call_id="save", tool_name="save")
    plain, intent = split_attachment_completion(scope.complete_group("a", result={"saved": True}))
    receipt = seal_attachment_completion(plain, intent, execution_id="run", tool_call_id="save", tool_name="save")
    history = [
        ModelRequest(parts=[ToolReturnPart("read", original, tool_call_id="old")]),
        ModelResponse(parts=[ToolCallPart("save", {}, "save"), ToolCallPart("read", {}, "new")]),
        ModelRequest(parts=[
            ToolReturnPart("save", receipt.return_value, metadata=receipt.metadata, tool_call_id="save"),
            ToolReturnPart("read", current, tool_call_id="new"),
        ]),
        ModelResponse(parts=[TextPart("truncated")], finish_reason="length"),
        ModelRequest(parts=[], metadata={OUTPUT_LIMIT_CORRECTION_METADATA_KEY: {
            "execution_id": "run", "dispatched": False, "reason": MODEL_OUTPUT_LIMIT_REASON,
        }}),
    ]
    source = decode_model_messages(encode_model_messages(history))
    model = TestModel()
    ctx = RunContext(deps=None, model=model, usage=RunUsage(), messages=source, run_id="run")
    request = ModelRequestContext(model=model, messages=source, model_settings=None,
                                  model_request_parameters=ModelRequestParameters())

    async def handler(projected: ModelRequestContext) -> ModelResponse:
        older = projected.messages[0].parts[0].content[0]
        newer = projected.messages[2].parts[1].content[0]
        assert not isinstance(older, ReferencedContent) and older.content == "old"
        assert isinstance(newer, ReferencedContent) and newer.retire_on == "group_completion"
        assert isinstance(source[0].parts[0].content[0], ReferencedContent)
        return ModelResponse(parts=[TextPart("final")])

    await CompactionCapability(None, limits=PromptLimits(), execution_id="run").wrap_model_request(
        ctx, request_context=request, handler=handler,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("throttle", (False, True))
async def test_attachment_cutoff_correction_keeps_current_media_without_replaying_save(tmp_path, monkeypatch, throttle):
    import json
    import httpx2

    from linktools.ai.capability import ToolResultsCapability
    from linktools.ai.model import _anthropic, create_model_binding

    from .test_anthropic_output_limit_correction import _response
    from .test_output_limit_correction import Answer

    requests = []
    rejected_bytes = []
    effects = []
    loaded = []

    async def load(ctx, item):
        loaded.append(item.identifier)
        return _IMAGE

    def grouped(name):
        ref = _reference()
        ref.origin = None
        ref.identifier = name
        return ref.with_presentation(summary=f"Summary: {name}", group="a", retire_on="group_completion")

    async def read(ctx: AgentContext[None]) -> ToolReturn:
        return ToolReturn(return_value="original", content=grouped("old"))

    async def save(ctx: AgentContext[None]) -> dict[str, bool]:
        effects.append("saved")
        return {"saved": True}

    class ResultHook(ToolResultsCapability[None]):
        async def process_tool_result(self, context, tool, arguments, result):
            if tool.name == "save":
                return context.attachments.complete_group("a", result=ToolReturn(return_value=result, content=grouped("new")))
            return result

    def handler(request):
        if throttle and len(requests) == 2:
            if not rejected_bytes:
                rejected_bytes.append(request.content)
                return httpx2.Response(429, headers={"Retry-After": "0"}, json={"type": "error", "error": {
                    "type": "rate_limit_error", "message": "synthetic throttle",
                }})
            assert request.content == rejected_bytes[0]
        body = json.loads(request.content)
        requests.append(body)
        step = len(requests)
        if step in (3, 4):
            return _response(block={"type": "text", "text": ""},
                             delta={"type": "text_delta", "text": '{"value":'},
                             stop="max_tokens", sequence=step, output_tokens=32768)
        # Return the new media together with the save receipt on the cutoff frontier.
        name = {1: "read", 2: "save", 5: "final_result"}[step]
        return _response(block={"type": "tool_use", "name": name, "id": f"call-{step}", "input": {}},
                         delta={"type": "input_json_delta", "partial_json": '{"value":7}' if step == 5 else "{}"},
                         stop="tool_use", sequence=step)

    monkeypatch.setattr(_anthropic, "DefaultAsyncHttpxClient", lambda **kwargs:
                        httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **kwargs))
    features = RuntimeFeatures("attachment-cutoff", defaults={
        "execution": {"retain_history": True, "checkpoints": True, "model_output_retries": 2},
    })
    features.capability(SessionCapability(checkpoints=True), scope="runtime")
    features.capability(ReferencedInputsCapability(load), id=_SOURCE.id, revision=_SOURCE.revision, scope="agent")
    features.capability(ResultHook(), id="material-result", scope="agent")
    features.tool(read, effect_policy="replay_safe")
    features.tool(save, effect_policy="non_replay_safe")
    features.model("default", create_model_binding(
        api="anthropic", model="fixture", base_url="https://offline.invalid/v1",
        api_key="synthetic", input_types=("image",), max_retries=int(throttle), retry_delay=0,
        model_settings={"max_tokens": 32768},
    ))
    features.agent("default", allow_tools=("read", "save"), output_schema=Answer.model_json_schema())
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")
    async with Persistence.open("attachment-cutoff", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=Authorization(),
    ) as runtime:
        execution = await runtime.agents.get().start("Inspect")
        result = (await execution.wait(timeout_seconds=15)).result
        assert result.status is ExecutionStatus.SUCCEEDED, result
    assert effects == ["saved"]
    assert loaded == ["old", "new", "new", "new"]
    assert len(requests) == 5 and len(rejected_bytes) == int(throttle)
    texts = [json.dumps(request["messages"]) for request in requests]
    assert '"type": "image"' in texts[1]
    for correction in requests[3:]:
        assert [tool["name"] for tool in correction["tools"]] == ["final_result"]
    for message in texts[2:]:
        assert message.count('"type": "image"') == 1
        assert "Summary: old" in message
