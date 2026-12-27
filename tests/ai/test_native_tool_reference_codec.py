#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared wire recognition contract for the three native tool reference readers."""

import pytest

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence._message_root import (
    NativeMessageRoot, NativeMessageSlice, NativeToolArgumentsReference, NativeToolResultReference,
)
from linktools.ai.persistence._native_tool_error import NativeToolErrorReference
from linktools.ai.persistence.codec import (
    native_tool_arguments_reference, native_tool_error_reference, native_tool_result_reference,
)
from linktools.ai.steps import native_store_key


@pytest.fixture(params=["result", "arguments", "error"])
def reference_case(request: pytest.FixtureRequest) -> tuple:
    kind = f"native_tool_{request.param}"
    store_key = native_store_key("test", "tenant")
    root = NativeMessageRoot("group", store_key, (NativeMessageSlice("a" * 64, 1, 0, 1),))
    cases = {
        "result": (native_tool_result_reference, NativeToolResultReference(
            root, 0, "tool", "call", "template", "b" * 64, 1)),
        "arguments": (native_tool_arguments_reference, NativeToolArgumentsReference(root, 0, "tool", "call")),
        "error": (native_tool_error_reference, NativeToolErrorReference("group", store_key, "run", "receipt")),
    }
    reader, reference = cases[request.param]
    wrapper = {"$dataclass": "stored_payload", "schema": 1, "fields": {"content": reference.to_json()}}
    return kind, reader, reference, wrapper


def test_native_tool_reference_round_trip(reference_case: tuple) -> None:
    _, reader, reference, wrapper = reference_case
    assert reader(wrapper) == reference


@pytest.mark.parametrize("content", [None, "inline", {"unrelated": "value"}])
def test_native_tool_reference_ignores_nonmatching_content(reference_case: tuple, content: object) -> None:
    _, reader, _, wrapper = reference_case
    wrapper["fields"]["content"] = content
    assert reader(wrapper) is None


@pytest.mark.parametrize("damage,reason", [
    ("fields", "fields_not_object"),
    ("inline", "reference_has_inline_payload_fields"),
    ("content", "reference_fields_invalid"),
])
def test_native_tool_reference_rejects_malformed_reference(
    reference_case: tuple, damage: str, reason: str,
) -> None:
    kind, reader, _, wrapper = reference_case
    if damage == "fields":
        wrapper["fields"] = []
    elif damage == "inline":
        wrapper["fields"]["kind"] = "inline"
    else:
        wrapper["fields"]["content"] = {f"${kind}": None}
    with pytest.raises(AIError) as caught:
        reader(wrapper)
    assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert caught.value.safe_details == {"phase": "persistence_codec", "reason": f"{kind}_{reason}"}
    if damage == "content":
        assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("schema,code", [
    (0, ErrorCode.STORAGE_INTEGRITY_ERROR),
    (2, ErrorCode.STORAGE_VERSION_UNSUPPORTED),
])
def test_native_tool_reference_validates_wrapper_before_inline_fields(
    reference_case: tuple, schema: int, code: ErrorCode,
) -> None:
    _, reader, _, wrapper = reference_case
    wrapper["schema"] = schema
    wrapper["fields"]["kind"] = "inline"
    with pytest.raises(AIError) as caught:
        reader(wrapper)
    assert caught.value.code is code
    if schema == 0:
        assert caught.value.safe_details["reason"] == "dataclass_schema_version_invalid"


def test_native_tool_reference_rejects_wrong_wrapper_discriminator(reference_case: tuple) -> None:
    _, reader, _, wrapper = reference_case
    wrapper["$dataclass"] = "tool_operation"
    with pytest.raises(AIError) as caught:
        reader(wrapper)
    assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert caught.value.safe_details["reason"] == "dataclass_discriminator_mismatch"
