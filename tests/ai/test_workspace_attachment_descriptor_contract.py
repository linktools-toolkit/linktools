#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Workspace input occurrence metadata remains canonical across input routes."""

import pytest

from linktools.ai.core import JsonValue, WorkspaceFileInput, canonical_sha256
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model._attachment import input_attachment_views


def test_workspace_prompt_and_independent_file_share_canonical_descriptor() -> None:
    raw: dict[str, JsonValue] = {
        "media_type": "image/png", "size": 7, "digest": "a" * 64, "input_identifier": "synthetic",
    }
    prompt = input_attachment_views((WorkspaceFileInput("fixture.png"),),
                                    ({**raw, "_prompt_occurrence": True},))
    independent = input_attachment_views("question", (raw,))
    assert prompt == independent == ({
        "fact": "accepted",
        "attachment_id": canonical_sha256({
            "contract": "attachment-occurrence-v1", "source": "workspace", "position": 0,
            "content_key": raw["digest"],
        }),
        "source": "workspace", "media_type": raw["media_type"], "size": raw["size"],
        "digest": raw["digest"], "content_key": raw["digest"], "input_identifier": raw["input_identifier"],
        "position": 0, "call_id": None,
    },)


def test_workspace_occurrences_keep_prompt_then_independent_order_and_distinct_identity() -> None:
    raw: dict[str, JsonValue] = {"media_type": "image/png", "size": 7, "digest": "a" * 64}
    facts = input_attachment_views(
        (WorkspaceFileInput("fixture.png"),),
        ({**raw, "input_identifier": "independent"},
         {**raw, "input_identifier": "prompt", "_prompt_occurrence": True}),
    )
    assert tuple(item["input_identifier"] for item in facts) == ("prompt", "independent")
    assert tuple(item["position"] for item in facts) == (0, 1)
    assert facts[0]["content_key"] == facts[1]["content_key"]
    assert facts[0]["attachment_id"] != facts[1]["attachment_id"]


@pytest.mark.parametrize("prompt,reason", (
    (True, "workspace_attachment_metadata_invalid"),
    (False, "attachment_content_metadata_invalid"),
))
@pytest.mark.parametrize("field,value", (("media_type", ""), ("size", True), ("digest", "A" * 64)))
def test_workspace_routes_preserve_distinct_invalid_metadata_reasons(
    prompt: bool, reason: str, field: str, value: JsonValue,
) -> None:
    raw: dict[str, JsonValue] = {
        "media_type": "image/png", "size": 7, "digest": "a" * 64, "_prompt_occurrence": prompt,
    }
    raw[field] = value
    with pytest.raises(AIError) as raised:
        input_attachment_views((WorkspaceFileInput("fixture.png"),) if prompt else "question", (raw,))
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {"phase": "attachment_descriptor", "reason": reason}
