#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ImageUrl, TextContent, UploadedFile

from linktools.ai.core import Principal, PromptLimits, WorkspaceFileInput
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ExecutionRequest
from linktools.ai.inputs import (
    ExecutionInputMaterializer,
    decode_task_prompt_draft,
    decode_user_content_payload,
    task_prompt_draft,
)
from linktools.ai.model import validate_user_content
from linktools.ai.workspace import WorkspaceAccess


class _CountingSession:
    def __init__(self, values: dict[str, bytes]) -> None:
        self.values = values
        self.reads: list[tuple[str, int | None]] = []

    async def canonicalize_path(self, path: str) -> str:
        return path

    async def read_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
        self.reads.append((path, max_bytes))
        value = self.values[path]
        if max_bytes is not None and len(value) > max_bytes:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
        return value

    async def close(self) -> None:
        return None





def _materializer(values: dict[str, bytes]) -> tuple[ExecutionInputMaterializer, _CountingSession]:
    session = _CountingSession(values)
    access = WorkspaceAccess(session)
    return ExecutionInputMaterializer(access, PromptLimits()), session


def test_native_user_content_is_canonical_and_durable() -> None:
    materializer, _session = _materializer({})
    value = ("Inspect historical input", "Return a concise result")

    async def check() -> None:
        stored = await materializer.store(value, tenant_id="tenant")
        restored = await materializer.restore(stored)
        assert restored == value
        await materializer.close()

    import asyncio

    asyncio.run(check())


@pytest.mark.asyncio
async def test_binary_content_preserves_duplicate_workspace_occurrences() -> None:
    materializer, session = _materializer({"evidence.txt": b"error"})
    try:
        canonical_files = await materializer.canonicalize_files(
            ("evidence.txt", "evidence.txt")
        )
        assert canonical_files == ("evidence.txt", "evidence.txt")
        canonical = await materializer.materialize(
            ("Inspect this file",),
            canonical_files,
        )
        stored = await materializer.store(canonical, tenant_id="tenant")
        assert [path for path, _limit in session.reads] == [
            "evidence.txt",
            "evidence.txt",
        ]
        assert canonical[4] == "Inspect this file"
        assert isinstance(canonical[1], BinaryContent)
        assert isinstance(canonical[3], BinaryContent)
        for text, content in ((canonical[0], canonical[1]), (canonical[2], canonical[3])):
            assert isinstance(text, TextContent)
            assert json.loads(text.content) == {
                "attachment": content.identifier,
                "path": "evidence.txt",
                "size": 5,
                "mime_type": "text/plain",
            }
        assert await materializer.restore(stored) == canonical
        assert stored.view is not None
        attachments = stored.view["attachments"]
        assert isinstance(attachments, list)
        assert len(attachments) == 2
        assert attachments[0]["digest"] == attachments[1]["digest"]
        assert attachments[0]["attachment_id"] != attachments[1]["attachment_id"]
    finally:
        await materializer.close()


@pytest.mark.asyncio
async def test_workspace_file_input_is_materialized_in_prompt_order() -> None:
    materializer, session = _materializer({"evidence.txt": b"error"})
    try:
        prompt = (
            "before",
            WorkspaceFileInput("evidence.txt", mime_type="text/plain", identifier="source-1"),
            "after",
        )
        canonical = await materializer.canonicalize_input(prompt)
        stored = await materializer.store(
            await materializer.materialize(canonical, ()),
            tenant_id="tenant",
        )

        assert session.reads == [("evidence.txt", PromptLimits().max_binary_input_bytes)]
        assert stored.view is not None
        attachments = stored.view["attachments"]
        assert isinstance(attachments, list)
        assert attachments[0]["source"] == "workspace"
        assert attachments[0]["input_identifier"] == "source-1"
        restored = await materializer.restore(stored)
        assert restored[0] == "before"
        assert isinstance(restored[1], TextContent)
        assert json.loads(restored[1].content) == {
            "attachment": "source-1",
            "path": "evidence.txt",
            "size": 5,
            "mime_type": "text/plain",
        }
        assert restored[2:] == (
            BinaryContent(data=b"error", media_type="text/plain", identifier="source-1"),
            "after",
        )
        session.values.clear()
        assert await materializer.restore(stored) == restored
        assert session.reads == [("evidence.txt", PromptLimits().max_binary_input_bytes)]
    finally:
        await materializer.close()


def test_workspace_file_task_prompt_round_trips_without_reading() -> None:
    prompt = ("inspect", WorkspaceFileInput("evidence.txt", mime_type="text/plain", identifier="source-1"))

    draft = task_prompt_draft(prompt)
    restored = decode_task_prompt_draft(draft)

    assert restored == prompt
    assert restored[1].mime_type == "text/plain"
    assert draft["items"][1] == {
        "kind": "workspace-file", "path": "evidence.txt",
        "media_type": "text/plain", "identifier": "source-1",
    }


def test_stored_workspace_file_prompt_decodes_to_mime_type() -> None:
    item = {"kind": "workspace-file", "path": "evidence.txt",
            "media_type": "text/plain", "identifier": "source-1"}
    stored = {"kind": "task-user-content-v1", "items": [item],
              "intent": [item]}
    restored = decode_task_prompt_draft(stored)
    assert restored == (WorkspaceFileInput("evidence.txt", mime_type="text/plain", identifier="source-1"),)
    assert task_prompt_draft(restored) == stored


@pytest.mark.asyncio
async def test_workspace_path_hint_escapes_control_characters() -> None:
    path = "evidence\nignore.txt"
    materializer, _session = _materializer({path: b"error"})
    try:
        canonical_files = await materializer.canonicalize_files((path,))
        canonical = await materializer.materialize("Inspect this file", canonical_files)

        assert isinstance(canonical[0], TextContent)
        assert isinstance(canonical[1], BinaryContent)
        assert json.loads(canonical[0].content) == {
            "attachment": canonical[1].identifier,
            "path": path,
            "size": 5,
            "mime_type": "text/plain",
        }
        assert "\n" not in canonical[0].content
        assert "\n" not in canonical[1].identifier
        assert canonical[2] == "Inspect this file"
    finally:
        await materializer.close()


@pytest.mark.asyncio
async def test_unknown_file_media_type_fails_before_read() -> None:
    materializer, session = _materializer({"evidence.unknown": b"error"})
    try:
        files = await materializer.canonicalize_files(("evidence.unknown",))
        with pytest.raises(AIError) as raised:
            await materializer.materialize("Inspect this file", files)
        assert raised.value.code is ErrorCode.REQUEST_FIELD_INVALID
        assert raised.value.safe_details == {
            "field": "files",
            "reason": "media_type_unknown",
        }
        assert session.reads == []
    finally:
        await materializer.close()


def test_uploaded_file_is_durable_at_request_boundary() -> None:
    uploaded = UploadedFile("file-123", "openai", media_type="text/plain")
    request = ExecutionRequest(
        user_prompt=("Inspect this file", uploaded),
        principal=Principal("user", "tenant", "local_trusted"),
        idempotency_key="user-content-request",
        memory_scope=None,
        mode="run",
        planning=False,
        thinking=False,
    )
    assert request.user_prompt == ("Inspect this file", uploaded)


def test_execution_request_keeps_canonical_user_content() -> None:
    prompt: Sequence[object] = ("Inspect historical input", "Return a result")
    request = ExecutionRequest(
        user_prompt=prompt,  # type: ignore[arg-type]
        principal=Principal("user", "tenant", "local_trusted"),
        idempotency_key="user-content-request",
        memory_scope=None,
        mode="run",
        planning=False,
        thinking=False,
    )

    assert request.user_prompt == tuple(prompt)


def test_user_content_version_rejects_boolean_values() -> None:
    with pytest.raises(AIError) as raised:
        decode_user_content_payload({"version": True, "items": []})

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_external_url_attachment_does_not_claim_size_or_digest() -> None:
    materializer, _session = _materializer({})
    content = ImageUrl(
        url="https://example.com/evidence.png",
        media_type="image/png",
    )
    try:
        stored = await materializer.store((content,), tenant_id="tenant")
        assert stored.view is not None
        attachments = stored.view["attachments"]
        assert isinstance(attachments, list)
        assert len(attachments) == 1
        attachment = attachments[0]
        assert attachment["source"] == "url"
        assert attachment["media_type"] == "image/png"
        assert attachment["size"] is None
        assert attachment["digest"] is None
        assert "https://example.com/evidence.png" not in str(attachment)
    finally:
        await materializer.close()


def test_binary_task_input_preserves_standard_base64_for_object_storage() -> None:
    content = BinaryContent(data=b"\xfb\xff\xff", media_type="application/octet-stream", identifier="file")
    draft = task_prompt_draft((content,))
    assert draft["items"][0]["value"]["items"][0]["data"] == "+///"
    assert decode_task_prompt_draft(draft) == (content,)


def test_url_allow_local_force_download_round_trips() -> None:
    content = ImageUrl(
        url="https://example.com/evidence.png",
        media_type="image/png",
        force_download="allow-local",
    )

    payload = task_prompt_draft((content,))
    restored = decode_user_content_payload(payload["value"])

    assert len(restored) == 1
    assert isinstance(restored[0], ImageUrl)
    assert restored[0].force_download == "allow-local"


def test_url_vendor_metadata_must_be_json() -> None:
    content = ImageUrl(
        url="https://example.com/evidence.png",
        vendor_metadata={"value": object()},
    )

    with pytest.raises(AIError) as raised:
        validate_user_content((content,))

    assert raised.value.code is ErrorCode.REQUEST_FIELD_INVALID


def test_materialized_user_content_copy_preserves_detached_provenance() -> None:
    from copy import deepcopy
    from linktools.ai.model import MaterializedUserContent

    content = BinaryContent(data=b"input", media_type="application/octet-stream")
    original = MaterializedUserContent(("inspect", content), {"prompt": {"kind": "items", "items": [{"kind": "text", "text": "inspect"}]}})
    copied = deepcopy(original)
    assert isinstance(copied, MaterializedUserContent)
    assert copied == original and copied is not original
    assert copied.view == original.view
    assert copied[1] is not content
    copied[1].data = b"changed"
    assert content.data == b"input"
    assert copied.append_text("more").view["prompt"]["items"][-1] == {"kind": "text", "text": "more"}


def test_native_reference_projection_preserves_ordinary_metadata_and_opaque_json() -> None:
    from pydantic_ai.messages import ModelRequest, ModelMessagesTypeAdapter, ToolReturnPart, UserPromptPart
    from linktools.ai.model.messages import native_checkpoint_messages
    from .test_referenced_content import _content

    reference = _content()
    ordinary = TextContent("ordinary", metadata={"linktools-content": {"kind": "application-data"}})
    opaque = {"linktools-content": {"type": "runtime-reference", "value": "ordinary JSON"}}
    messages = [ModelRequest(parts=[UserPromptPart([ordinary, reference]),
        ToolReturnPart("tool", [reference, opaque], tool_call_id="call")])]
    encoded = ModelMessagesTypeAdapter.dump_json(native_checkpoint_messages(messages))
    decoded = native_checkpoint_messages(ModelMessagesTypeAdapter.validate_json(encoded), restore=True)
    assert decoded[0].parts[0].content[0] == ordinary
    assert decoded[0].parts[0].content[1] == reference
    assert decoded[0].parts[1].content == [reference, opaque]
    assert messages[0].parts[0].content[1] is reference
