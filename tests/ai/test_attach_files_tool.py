#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Whole-file read_file input contracts."""
from linktools.ai.model import create_model_binding

from ._runtime_test_helpers import workspace_features

from pathlib import Path
import mimetypes

from ._runtime_test_helpers import FileToolsStub

import pytest
from pydantic_ai.messages import BinaryContent, ToolReturn

from ._runtime_test_helpers import tool_run_context

from linktools.ai.capability import (
    ToolCallRetry,
    filesystem_capabilities,
)
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.model import ModelBinding
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.runtime._tool_boundary import (
    ManagedToolDescriptor,
    BoundaryToolset,
)
from linktools.ai.workspace import Workspace


async def _workspace_tool_contributions(workspace: Workspace):
    return tuple(
        (await workspace_features("workspace", workspace=workspace).resolve()).contributions
    )


class _AttachmentSession(FileToolsStub):
    def __init__(self, values: dict[str, bytes]) -> None:
        self.values = values
        self.canonicalized: list[str] = []
        self.reads: list[str] = []

    async def canonicalize_path(self, path: str) -> str:
        self.canonicalized.append(path)
        return path

    async def inspect_file(self, path: str, *, max_bytes=None) -> dict:
        try:
            value = self.values[path]
        except KeyError as error:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND, safe_details={}) from error
        return {"bytes_read": 0, "is_text": False, "mime_type": mimetypes.guess_type(path)[0],
                "size": len(value), "state": "stable", "type_source": "extension"}

    async def read_bytes(self, path: str, *, max_bytes: int | None = None,
                         expected_state: str | None = None) -> bytes:
        self.reads.append(path)
        try:
            value = self.values[path]
        except KeyError as error:
            raise AIError(ErrorCode.STORAGE_NOT_FOUND, safe_details={}) from error
        if max_bytes is not None and len(value) > max_bytes:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={})
        return value

    async def close(self) -> None:
        return None


class _RepositoryBoundary:
    def __init__(self) -> None:
        self.path_fields: tuple[str, ...] | None = None

    def render(self) -> str:
        return ""

    async def check(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, object],
        path_fields: tuple[str, ...],
        approved: bool = False,
    ) -> None:
        del tool_name, tool_call_id, arguments
        self.path_fields = path_fields


async def _boundary(
    workspace: Workspace,
    session: _AttachmentSession,
    repository: _RepositoryBoundary | None = None,
    *,
    model_binding: ModelBinding | None = None,
) -> tuple[BoundaryToolset, object]:
    capability = filesystem_capabilities(
        workspace,
        ("read_file",),
        backend=session,  # type: ignore[arg-type]
        model_binding=model_binding,
    )[0]
    boundary = BoundaryToolset(
        (capability.get_toolset(),),
        {
            "read_file": ManagedToolDescriptor(
                effect_owner="none",
                effect_policy="none",
                tool_class="filesystem.read",
                workspace_path_fields=("path",),
            )
        },
        id="workspace-boundary",
        permission_policy=workspace.policy.tool_permissions,
        workspace_backend=session,  # type: ignore[arg-type]
        repository_boundary=repository,
    )
    tools = await boundary.get_tools(tool_run_context())  # type: ignore[arg-type]
    return boundary, tools["read_file"]


@pytest.mark.asyncio
async def test_whole_file_read_declares_multi_path_workspace_metadata(tmp_path: Path) -> None:
    contributions = await _workspace_tool_contributions(
        Workspace.load(tmp_path)
    )
    tool = next(item.value for item in contributions if item.id == "read_file")

    assert tool.tool_def.metadata == {  # type: ignore[attr-defined]
        "linktools.ai.effect_policy": "none",
        "linktools.ai.plan_safe": True,
        "linktools.ai.tool_class": "filesystem.read",
        "linktools.ai.path_fields": ["path"],
        "linktools.ai.context_dedupe": "workspace_file_read_v1",
    }


@pytest.mark.asyncio
async def test_whole_file_read_preserves_duplicate_attachment_occurrences(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    session = _AttachmentSession({"evidence.png": b"png"})
    repository = _RepositoryBoundary()
    boundary, tool = await _boundary(workspace, session, repository)
    context = tool_run_context()

    result = await boundary.call_tool(  # type: ignore[arg-type]
        "read_file",
        {"as_file": True, "path": ["evidence.png", "evidence.png"]},
        context,
        tool,
    )

    assert isinstance(result, ToolReturn)
    expected = {
        "path": "evidence.png",
        "mime_type": "image/png",
        "size": 3,
        "sha256": "8f8cbb7dcf46e0bc7d53265749a6c17d116093a6ba95e442764060c76fd4a86c",
    }
    assert result.return_value[0] == {"files": [dict(expected, input_index=index, type_source="extension",
                                                                  attachment=result.return_value[index + 1].identifier)
                                                         for index in range(2)], "texts": []}
    assert result.content is None
    binary = [item for item in result.return_value[1:] if isinstance(item, BinaryContent)]
    assert len(binary) == 2
    assert all(item.media_type == "image/png" for item in binary)
    assert binary[0].identifier != binary[1].identifier
    assert session.canonicalized == ["evidence.png", "evidence.png"]
    assert session.reads == ["evidence.png", "evidence.png"]
    assert repository.path_fields == ("path",)


@pytest.mark.asyncio
async def test_whole_file_read_keeps_workspace_paths_out_of_extra_text(tmp_path: Path) -> None:
    path = "evidence\nignore.png"
    workspace = Workspace.load(tmp_path)
    session = _AttachmentSession({path: b"png"})
    boundary, tool = await _boundary(workspace, session)

    result = await boundary.call_tool(  # type: ignore[arg-type]
        "read_file",
        {"as_file": True, "path": [path]},
        tool_run_context(),
        tool,
    )

    assert isinstance(result, ToolReturn)
    assert result.return_value[0] == {
        "files": [
            {
                "path": path,
                "attachment": result.return_value[1].identifier,
                "input_index": 0,
                "type_source": "extension",
                "mime_type": "image/png",
                "size": 3,
                "sha256": "8f8cbb7dcf46e0bc7d53265749a6c17d116093a6ba95e442764060c76fd4a86c",
            }
        ],
        "texts": [],
    }
    assert result.content is None
    binary = [item for item in result.return_value[1:] if isinstance(item, BinaryContent)]
    assert len(binary) == 1
    assert "\n" not in binary[0].identifier


@pytest.mark.asyncio
async def test_whole_file_read_returns_no_partial_result_when_one_file_fails(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    session = _AttachmentSession({"first.png": b"png"})
    boundary, tool = await _boundary(workspace, session)

    with pytest.raises(ToolCallRetry):
        await boundary.call_tool(  # type: ignore[arg-type]
            "read_file",
            {"as_file": True, "path": ["first.png", "missing.png"]},
            tool_run_context(),
            tool,
        )

    assert session.reads == []  # All sources are inspected before any body is returned.


@pytest.mark.asyncio
async def test_whole_file_read_rejects_unknown_media_type_before_read(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    session = _AttachmentSession({"evidence.unknown": b"body"})
    boundary, tool = await _boundary(workspace, session)

    with pytest.raises(ToolCallRetry):
        await boundary.call_tool(  # type: ignore[arg-type]
            "read_file",
            {"as_file": True, "path": ["evidence.unknown"]},
            tool_run_context(),
            tool,
        )

    assert session.reads == []


@pytest.mark.asyncio
async def test_whole_file_read_rejects_unknown_image_before_read(
    tmp_path: Path,
) -> None:
    workspace = Workspace.load(tmp_path)
    session = _AttachmentSession({"evidence.png": b"png"})
    boundary, tool = await _boundary(workspace, session, model_binding=create_model_binding(api='openai', model="gpt-test"))

    with pytest.raises(
        ToolCallRetry,
        match="model",
    ):
        await boundary.call_tool(  # type: ignore[arg-type]
            "read_file",
            {"as_file": True, "path": ["evidence.png"]},
            tool_run_context(),
            tool,
        )

    assert session.canonicalized == ["evidence.png"]
    assert session.reads == []


def test_native_file_results_keep_parallel_attachment_provenance() -> None:
    from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart
    from linktools.ai.model._attachment import bind_tool_return_attachments, has_binary_attachment_metadata, request_attachment_facts

    receipt = {"files": [{"path": "one.png", "input_index": 0, "mime_type": "image/png", "size": 3,
                           "sha256": "8f8cbb7dcf46e0bc7d53265749a6c17d116093a6ba95e442764060c76fd4a86c"}]}
    parts = []
    for call_id in ("first", "second"):
        result = bind_tool_return_attachments("read_file", call_id, ToolReturn(
            return_value=[receipt, BinaryContent(b"png", media_type="image/png")],
            content="explicit extra user text",
        ))
        assert result.content == "explicit extra user text"
        parts.append(ToolReturnPart("read_file", result.return_value, tool_call_id=call_id))
    original = BinaryContent(b"png", media_type="image/png", identifier="ordinary-user")
    request = ModelRequest(parts=[*parts, UserPromptPart([original])])
    accepted: set[str] = set()
    facts = request_attachment_facts([request], (), accepted_attachment_ids=accepted)
    assert [(fact["fact"], fact["call_id"]) for fact in facts] == [
        ("accepted", "first"), ("included_in_request", "first"),
        ("accepted", "second"), ("included_in_request", "second"),
    ]
    assert parts[0].content[1].identifier != parts[1].content[1].identifier
    assert has_binary_attachment_metadata(parts[0].content[1], request)
    assert has_binary_attachment_metadata(parts[1].content[1], request)
    assert not has_binary_attachment_metadata(original, request)
    again = request_attachment_facts([request], (), accepted_attachment_ids=accepted)
    assert [(fact["fact"], fact["call_id"]) for fact in again] == [
        ("included_in_request", "first"), ("included_in_request", "second"),
    ]
