#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json

import pytest
from pydantic import BaseModel, ValidationError
from linktools.ai.core import canonical_json_bytes
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model.messages import decode_model_messages, encode_model_messages
from pydantic_ai import RequestUsage
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UploadedFile,
    UserPromptPart,
)


def test_model_message_round_trip_is_canonical() -> None:
    messages = (ModelRequest(parts=[UserPromptPart(content="hello")]),)

    first = encode_model_messages(messages)
    second = encode_model_messages(messages)

    assert first == second
    assert first == canonical_json_bytes(json.loads(first.decode("utf-8")))
    assert decode_model_messages(first) == messages


def test_model_message_wire_is_linktools_owned() -> None:
    message = ModelRequest(parts=[UserPromptPart(content="hello")])
    value = json.loads(encode_model_messages((message,)).decode("utf-8"))

    from pydantic_ai.messages import ModelMessagesTypeAdapter

    native, = ModelMessagesTypeAdapter.dump_python([message], mode="json")
    assert value == [{**native, "version": 1}]


def test_model_message_round_trip_preserves_usage_extensions() -> None:
    usage = RequestUsage(
        input_tokens=5,
        details={"reasoning_tokens": 3},
        future_tokens=42,
        label="original",
        zero_tokens=0,
    )
    messages = (ModelResponse(parts=[], usage=usage),)

    decoded = decode_model_messages(encode_model_messages(messages))

    assert len(decoded) == 1
    assert isinstance(decoded[0], ModelResponse)
    assert decoded[0].usage == usage
    assert decoded[0].usage.__dict__["future_tokens"] == 42
    assert decoded[0].usage.__dict__["label"] == "original"


def test_model_message_round_trip_snapshots_arbitrary_metadata_as_json() -> None:
    class Metadata(BaseModel):
        count: int

    response = ModelResponse(
        parts=[],
        metadata={
            "model": Metadata(count=2),
            "bytes": b"abc",
            "values": {"beta", "alpha"},
        },
    )

    restored = decode_model_messages(
        encode_model_messages((response,))
    )[0]

    assert isinstance(restored, ModelResponse)
    assert restored.metadata == {
        "model": {"count": 2},
        "bytes": "YWJj",
        "values": ["alpha", "beta"],
    }


def test_model_message_round_trip_preserves_retry_error_details() -> None:
    class Payload(BaseModel):
        count: int

    try:
        Payload(count="invalid")  # type: ignore[arg-type]
    except ValidationError as error:
        retry = RetryFeedbackPart(
            error.errors(include_url=False, include_context=False),
            retry=RetryInfo(cause="validation_error"),
        )
    else:
        raise AssertionError("expected validation error")

    decoded = decode_model_messages(
        encode_model_messages((ModelRequest(parts=[retry]),))
    )

    restored = decoded[0].parts[0]
    assert isinstance(restored, RetryFeedbackPart)
    assert restored.retry == retry.retry
    assert restored.content == retry.content
    assert isinstance(restored.content, list)
    assert isinstance(restored.content[0]["loc"], tuple)


def test_model_message_round_trip_preserves_uploaded_file_media_type() -> None:
    messages = (
        ModelRequest(
            parts=[UserPromptPart([UploadedFile("report.png", "openai")])]
        ),
    )

    decoded = decode_model_messages(encode_model_messages(messages))

    uploaded = decoded[0].parts[0].content[0]
    assert isinstance(uploaded, UploadedFile)
    assert uploaded.media_type == "image/png"


def test_model_message_reader_maps_invalid_binary_to_integrity_error() -> None:
    messages = (
        ModelRequest(
            parts=[
                UserPromptPart(
                    [
                        BinaryContent(
                            b"binary",
                            media_type="application/octet-stream",
                        )
                    ]
                )
            ]
        ),
    )
    value = json.loads(encode_model_messages(messages).decode("utf-8"))
    value[0]["parts"][0]["content"][0]["data"] = "***"

    with pytest.raises(AIError) as raised:
        decode_model_messages(canonical_json_bytes(value))

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_model_message_reader_maps_invalid_usage_cost_to_integrity_error() -> None:
    value = json.loads(
        encode_model_messages((ModelResponse(parts=[]),)).decode("utf-8")
    )
    value[0]["usage"]["cost"] = "not-a-decimal"

    with pytest.raises(AIError) as raised:
        decode_model_messages(canonical_json_bytes(value))

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_model_message_reader_rejects_noncanonical_json() -> None:
    encoded = encode_model_messages(
        (ModelRequest(parts=[UserPromptPart(content="hello")]),)
    )

    with pytest.raises(AIError) as raised:
        decode_model_messages(b" " + encoded)

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {
        "phase": "model_message_decode", "reason": "model_message_json_noncanonical",
    }


@pytest.mark.parametrize("raw", (b"{", b"[NaN]", b"[Infinity]", b"[-Infinity]"))
def test_model_message_reader_rejects_invalid_persistence(raw: bytes) -> None:
    with pytest.raises(AIError) as raised:
        decode_model_messages(raw)

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize(
    ("version", "error_code"),
    (
        (True, ErrorCode.STORAGE_INTEGRITY_ERROR),
        (1.0, ErrorCode.STORAGE_INTEGRITY_ERROR),
        (2, ErrorCode.STORAGE_VERSION_UNSUPPORTED),
    ),
)
def test_model_message_version_requires_supported_integer(
    version: object, error_code: ErrorCode,
) -> None:
    value = json.loads(encode_model_messages((ModelRequest(parts=[]),)))
    value[0]["version"] = version
    with pytest.raises(AIError) as raised:
        decode_model_messages(canonical_json_bytes(value))
    assert raised.value.code is error_code


@pytest.mark.parametrize("thinking", [
    ThinkingPart("brief summary", id="rs-1", signature="encrypted", provider_name="openai",
                 provider_details={"raw_content": [{"type": "reasoning_text", "text": "returned text"}]}),
    ThinkingPart("returned thinking", signature="signed", provider_name="anthropic"),
    ThinkingPart("", id="redacted_thinking", signature="opaque", provider_name="anthropic"),
])
def test_thinking_round_trip_preserves_signed_and_opaque_tool_context(thinking: ThinkingPart) -> None:
    messages = (
        ModelResponse(parts=[thinking, ToolCallPart("lookup", {"key": 1}, tool_call_id="call-1")]),
        ModelRequest(parts=[ToolReturnPart("lookup", "result", tool_call_id="call-1")]),
    )
    assert decode_model_messages(encode_model_messages(messages)) == messages
