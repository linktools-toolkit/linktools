#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ordinary snapshot validation preserves native occurrences and row-size contracts."""

import hashlib
from collections.abc import Sequence

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart

from linktools.ai.core import canonical_json_bytes
from linktools.ai.errors import AIError
from linktools.ai.model.messages import CANONICAL_OUTPUT_TOOL_NAME, encode_model_messages
from linktools.ai.persistence._archive import ImmutableSequenceNode, archive_content_identity
from linktools.ai.persistence._archive_closure import NativeMessageClosure
from linktools.ai.persistence._message_root import NativeMessageRoot, NativeMessageSlice, NativeUserInputReference
from linktools.ai.persistence._ordinary_snapshot import validate_ordinary_turn_bindings, validate_ordinary_turn_messages
from linktools.ai.steps import native_store_key


def _closure(
    messages: Sequence[ModelMessage],
) -> tuple[NativeMessageClosure, NativeMessageRoot, dict[tuple[bytes, str], bytes]]:
    rows, slices, payloads = [], [], {}
    store = native_store_key("test", "tenant")
    for message in messages:
        raw = encode_model_messages((message,))
        identity = hashlib.sha256(raw).hexdigest()
        node = ImmutableSequenceNode(identity)
        rows.append({"store_key": store, "sha256": node.identity, "message_sha256": identity,
                     "tree_count": 1, "left_sha256": None, "right_sha256": None, "next_sha256": None})
        slices.append(NativeMessageSlice(node.identity, 1, 0, 1))
        payloads[store, identity] = raw
    return NativeMessageClosure(rows), NativeMessageRoot("a" * 32, store, tuple(slices)), payloads


def test_ordinary_turn_messages_preserve_scalar_and_structured_occurrences() -> None:
    closure, root, payloads = _closure((
        ModelRequest(parts=[UserPromptPart("用户")]),
        ModelResponse(parts=[ToolCallPart(CANONICAL_OUTPUT_TOOL_NAME, {"answer": "ok"}, tool_call_id="result")]),
        ModelRequest(parts=[ToolReturnPart(CANONICAL_OUTPUT_TOOL_NAME, "Final result processed.", tool_call_id="result")]),
    ))
    input_root = NativeMessageRoot(root.group_id, root.store_key, root.slices[:1])
    reference = NativeUserInputReference(input_root, 0)
    validate_ordinary_turn_messages(closure, payloads, (reference,), ((root, [1, 0]),))
    assert closure.retained_messages == set(payloads)
    with pytest.raises(AIError) as raised:
        validate_ordinary_turn_messages(closure, payloads, (reference,), ((root, [0, 0]),))
    assert raised.value.safe_details["reason"] == "structured_output_reference_invalid"


@pytest.mark.parametrize("damage", ["list", "multiple", "missing"])
def test_ordinary_invalid_input_precedes_transcript_validation(damage: str) -> None:
    parts = [UserPromptPart(["prompt"] if damage == "list" else "prompt")]
    if damage == "multiple":
        parts.append(UserPromptPart("second"))
    closure, root, payloads = _closure((ModelRequest(parts=parts),))
    if damage == "missing":
        payloads.clear()
    with pytest.raises(AIError) as raised:
        validate_ordinary_turn_messages(closure, payloads, (NativeUserInputReference(root, 0),), ((root, [1, 0]),))
    assert raised.value.safe_details["reason"] == "native_graph_input_is_not_singleton_scalar_prompt"


def test_ordinary_turn_messages_reject_missing_transcript_payload() -> None:
    closure, root, _ = _closure((ModelRequest(parts=[UserPromptPart("prompt")]),))
    with pytest.raises(AIError) as raised:
        validate_ordinary_turn_messages(closure, {}, (), ((root, [0, 0]),))
    assert raised.value.safe_details["reason"] == "structured_turn_output_does_not_match_transcript"


@pytest.mark.parametrize("frontier_larger", [False, True])
def test_ordinary_turn_binding_limits_use_larger_sidecar_at_exact_boundary(frontier_larger: bool) -> None:
    binding_key = bytes.fromhex("a" * 64)
    binding = {"agent": "fixture"}
    identity = archive_content_identity("execution-binding", binding_key.hex())
    request = {"input": "", "instruction_frontier": {"cursor": "x" * (300 if frontier_larger else 100)}}
    result = {"output": "y" * (100 if frontier_larger else 300)}
    sidecar_size = max(len(canonical_json_bytes(result)), len(canonical_json_bytes(request["instruction_frontier"])))
    fixed_size = len(canonical_json_bytes({"input": "", "binding": binding})) + sidecar_size
    request["input"] = "z" * (64 * 1024 - fixed_size)
    row = {"binding_key": binding_key, "request_json": request, "result_json": result}
    rows = {"turns": [row]}
    validate_ordinary_turn_bindings(rows, {identity: binding})
    assert "instruction_frontier" in request
    request["input"] += "z"
    with pytest.raises(AIError) as raised:
        validate_ordinary_turn_bindings(rows, {identity: binding})
    assert raised.value.safe_details["reason"] == "ordinary_session_turn_exceeds_row_payload_limits"
    with pytest.raises(AIError) as raised:
        validate_ordinary_turn_bindings(rows, {})
    assert raised.value.safe_details["reason"] == "ordinary_session_turn_binding_missing"
