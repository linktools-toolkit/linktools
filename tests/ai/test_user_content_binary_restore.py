#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict binary user-content restore without a second body-sized JSON buffer."""

import base64

import pytest
from pydantic import TypeAdapter
from pydantic_ai.messages import BinaryContent

from linktools.ai.core import canonical_json_bytes
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import decode_user_content_payload
from linktools.ai.model import _user_content_codec as codec
from linktools.ai.model.messages import decode_user_content_item, encode_user_content_item


@pytest.mark.parametrize("data", ["+/8=", "-_8=", "+/8", "ZA=", ""])
def test_binary_restore_preserves_sdk_base64_and_metadata_validation(data: str) -> None:
    wire = {"kind": "binary", "data": data, "media_type": "image/png", "identifier": "original",
            "vendor_metadata": {"provider": {"options": [1, "中", False]}}, "ignored": 1}
    expected = TypeAdapter(BinaryContent).validate_json(canonical_json_bytes(wire), strict=True)
    result = decode_user_content_item(wire)
    assert result == expected
    assert isinstance(result, BinaryContent)
    assert result.identifier == expected.identifier == "original"
    assert wire["data"] == data


@pytest.mark.parametrize("changes", [
    {"data": "ZB=="},
    {"data": "+_8="},
    {"data": " ZA=="},
    {"data": 1},
    {"media_type": 1},
    {"identifier": 1},
    {"vendor_metadata": []},
    {"media_type": ""},
])
def test_binary_restore_rejects_malformed_data_and_fields(changes: dict[str, object]) -> None:
    wire = {"kind": "binary", "data": "ZA==", "media_type": "text/plain"} | changes
    with pytest.raises(ValueError):
        decode_user_content_item(wire)
    with pytest.raises(AIError) as error:
        decode_user_content_payload({"items": [wire]})
    assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_large_binary_restore_does_not_reserialize_body(monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"\xfb\xff\xfe" * (2 * 1024 * 1024)
    encoded = base64.b64encode(data).decode("ascii")
    wire = {"kind": "binary", "data": encoded, "media_type": "image/png"}

    def encode_metadata(value: dict[str, object]) -> bytes:
        assert not value["data"]
        return canonical_json_bytes(value)

    with monkeypatch.context() as patch:
        patch.setattr(codec, "canonical_json_bytes", encode_metadata)
        result = decode_user_content_item(wire)
    assert isinstance(result, BinaryContent)
    assert result.data == data
    assert encode_user_content_item(result)["data"] == encoded
