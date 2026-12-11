#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A host grouping key is durable on the occurrence, not visible to the model."""

import base64
import json
from typing import cast

import httpx2
import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolReturn, ToolReturnPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

from linktools.ai.capability import AgentContext, ReferencedInputsCapability
from linktools.ai.model import ReferencedContent
from linktools.ai.model.messages import (
    RetiredReferencedContent, decode_model_messages, decode_tool_return_content, decode_user_content_item,
    encode_model_messages, encode_tool_return_content, encode_user_content_item, project_transient_binary_content,
)
from linktools.ai.runtime._harness import SummaryProviderModel

from .test_model_client_response_capture import _Stream
from .test_model_protocols import PROTOCOLS, model_binding, response
from .test_native_referenced_tool_delivery import _IMAGE, _SOURCE, _context, _messages, _reference


_GROUP = "synthetic host-only group"


def test_attachment_groups_are_durable_per_occurrence_and_optional() -> None:
    reference = _reference()
    first = cast(ReferencedContent, reference.with_presentation(summary="first", group=_GROUP)[0])
    second = cast(ReferencedContent, reference.with_presentation(summary="first", group="other")[0])
    presented_again = cast(ReferencedContent, first.with_presentation(summary="reused")[0])
    assert presented_again.attachment_group == _GROUP
    assert first != second and first.ref == second.ref == reference.ref
    assert reference.attachment_group is None
    assert first.with_origin(reference.origin).attachment_group == _GROUP
    plain = cast(ReferencedContent, reference.with_presentation(summary="first")[0])
    encoding = encode_user_content_item(plain)
    assert "attachment_group" not in encoding
    assert decode_user_content_item(encoding) == plain

    native = ToolReturn(return_value=[first, second, plain])
    restored = decode_tool_return_content(encode_tool_return_content(native))
    assert restored.return_value == native.return_value

    messages = [ModelRequest(parts=[UserPromptPart([first]), ToolReturnPart("read", [second, plain])])]
    raw = encode_model_messages(messages)
    assert encode_model_messages(decode_model_messages(raw)) == raw
    retired = project_transient_binary_content([*messages, ModelResponse(parts=[])])
    cold = decode_model_messages(encode_model_messages(retired))
    items = [item for part in cold[0].parts for item in part.content if isinstance(item, RetiredReferencedContent)]
    assert [item.reference.attachment_group for item in items] == [_GROUP, "other", None]
    assert [item.content for item in items] == ["first", "first", "first"]


@pytest.mark.parametrize("bad", [" ", "x" * 129, 5])
def test_attachment_groups_reject_malformed_values_at_authoring_and_readback(bad: object) -> None:
    source = _reference()
    with pytest.raises(ValueError):
        source.with_presentation(summary="image", group=cast(str, bad))
    payload = cast(dict, encode_user_content_item(source))
    with pytest.raises(ValueError):
        decode_user_content_item({**payload, "attachment_group": bad})
    with pytest.raises(ValueError):
        decode_user_content_item({**payload, "attachment_group": None})


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,api,model_name", PROTOCOLS)
async def test_group_key_never_reaches_provider_http(
    monkeypatch: pytest.MonkeyPatch, kind: str, api: str, model_name: str,
) -> None:
    sent: list[bytes] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.content)
        return httpx2.Response(
            200, stream=_Stream([json.dumps(response(api)).encode()]), headers={"content-type": "application/json"},
        )

    async def load(ctx: AgentContext[None], content: ReferencedContent) -> bytes:
        assert content.attachment_group == _GROUP
        return _IMAGE

    reference = cast(ReferencedContent, _reference().with_presentation(summary="image", group=_GROUP)[0])
    messages = list(decode_model_messages(encode_model_messages(_messages(reference))))
    binding, _clients = model_binding(monkeypatch, kind, model_name, handler, input_types=["image"])
    model = SummaryProviderModel(
        binding.materialize(), context=_context(), binding=binding,
        referenced_inputs={_SOURCE: ReferencedInputsCapability(load)},
    )
    async with model:
        await model.request(messages, None, ModelRequestParameters())
    assert len(sent) == 1 and base64.b64encode(_IMAGE) in sent[0]
    assert b"attachment_group" not in sent[0] and _GROUP.encode() not in sent[0]
