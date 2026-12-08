#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Workspace model-facing contract regressions."""

from ._runtime_test_helpers import workspace_features

import json
from pathlib import Path

import pytest
from linktools.ai.capability import (
    ToolCallRetry,
    filesystem_capabilities,
)
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.workspace import LocalWorkspaceBackend, Workspace
from linktools.ai.capability import ShellCapability


async def _workspace_tool_contributions(workspace: Workspace):
    return tuple(
        item for item in (await workspace_features("workspace", workspace=workspace).resolve()).contributions
        if item.kind == "tool"
    )

from linktools.ai.workspace._request_validation import validate_request_values


def _golden_contract() -> dict[str, object]:
    path = (
        Path(__file__).parent
        / "fixtures"
        / "persistence"
        / "workspace_tool_metadata_current.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_workspace_tool_contracts_match_frozen_golden(tmp_path: Path) -> None:
    contributions = await _workspace_tool_contributions(Workspace.load(tmp_path))
    actual = {item.id: item.contract for item in contributions}
    assert actual == _golden_contract()


def test_local_semantic_validation_accepts_large_file_content() -> None:
    content = "x" * (8 * 1024 * 1024 + 1)
    params = {"path": "large.txt", "content": content, "expected_hash": None}

    validate_request_values(**params)


@pytest.mark.asyncio
async def test_workspace_missing_read_is_model_retry(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        capability = filesystem_capabilities(
            workspace,
            ("read_file",),
            backend=session,
        )[0]
        toolset = capability.get_toolset()
        with pytest.raises(ToolCallRetry, match="does not exist"):
            await toolset.tools["read_file"].function(None, "missing.txt")  # type: ignore[attr-defined]
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_invalid_read_window_explains_correction(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("line\n", encoding="utf-8")
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        capability = filesystem_capabilities(
            workspace,
            ("read_file",),
            backend=session,
        )[0]
        toolset = capability.get_toolset()
        with pytest.raises(ToolCallRetry, match="non-negative offset"):
            await toolset.tools["read_file"].function(None,   # type: ignore[attr-defined]
                "note.txt",
                offset=-1,
            )
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_invalid_utf8_edit_explains_text_boundary(tmp_path: Path) -> None:
    (tmp_path / "binary.txt").write_bytes(b"\xff")
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        capability = filesystem_capabilities(
            workspace,
            ("write_file",),
            backend=session,
        )[0]
        toolset = capability.get_toolset()
        with pytest.raises(ToolCallRetry, match="valid UTF-8 text"):
            await toolset.tools["write_file"].function(None,   # type: ignore[attr-defined]
                "binary.txt",
                "new",
                old_text="old",
            )
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_edit_miss_explains_unique_match_requirement(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("before\n", encoding="utf-8")
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        capability = filesystem_capabilities(
            workspace,
            ("write_file",),
            backend=session,
        )[0]
        toolset = capability.get_toolset()
        with pytest.raises(ToolCallRetry, match="matches exactly once"):
            await toolset.tools["write_file"].function(None,   # type: ignore[attr-defined]
                "note.txt",
                "after",
                old_text="missing",
            )
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_unknown_attachment_type_requires_model_support(tmp_path: Path) -> None:
    from linktools.ai.model import create_model_binding
    (tmp_path / "evidence.unknown").write_bytes(b"\x00\x01")
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        capability = filesystem_capabilities(
            workspace,
            ("read_file",),
            backend=session,
            model_binding=create_model_binding(api="openai", model="test", input_types=("image",)),
        )[0]
        toolset = capability.get_toolset()
        with pytest.raises(ToolCallRetry, match="does not support this file type"):
            await toolset.tools["read_file"].function(None,   # type: ignore[attr-defined]
                ["evidence.unknown"], as_file=True
            )
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_unknown_command_id_explains_source(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        toolset = ShellCapability.for_backend(("check_command",), backend=session).get_toolset()
        with pytest.raises(ToolCallRetry, match="command id"):
            await toolset.tools["check_command"].function(None, "missing-command")
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_pre_effect_write_failure_is_model_retry(tmp_path: Path) -> None:
    (tmp_path / "blocked").write_text("not a directory")
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        capability = filesystem_capabilities(
            workspace,
            ("write_file",),
            backend=session,
        )[0]
        toolset = capability.get_toolset()
        with pytest.raises(ToolCallRetry, match="invalid|directory"):
            await toolset.tools["write_file"].function(None,   # type: ignore[attr-defined]
                "blocked/report.txt",
                "report",
            )
        assert (tmp_path / "blocked").read_text() == "not a directory"
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_workspace_denied_shell_command_is_model_retry(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    session = LocalWorkspaceBackend(workspace.root)
    await session.working_dir()
    try:
        toolset = ShellCapability.for_backend(("run_command",), backend=session).get_toolset()
        with pytest.raises(ToolCallRetry, match="not allowed"):
            await toolset.tools["run_command"].function(None, "ssh example.invalid")
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("can_read", [True, False])
async def test_real_runtime_corrects_guarded_workspace_write(tmp_path: Path, can_read: bool) -> None:
    import hashlib
    from pydantic_ai.messages import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from linktools.ai.capability import FileSystemCapability
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime, RuntimeFeatures
    from linktools.ai.workspace import Workspace
    from ._runtime_test_helpers import _Models

    root = tmp_path / "workspace"
    root.mkdir()
    note = root / "note.txt"
    note.write_text("before", encoding="utf-8")
    current_hash = hashlib.sha256(b"before").hexdigest()
    calls = 0

    async def model(messages, info):
        nonlocal calls
        calls += 1
        name = "write_file"
        args = {"path": "note.txt", "content": "after"}
        if calls == 1:
            schema = next(tool.parameters_json_schema for tool in info.function_tools if tool.name == name)
            description = schema["properties"]["expected_hash"]["description"]
            assert "caller" in description and "full_metadata=true if available" in description
            args["expected_hash"] = "invalid-SYNTHETIC_SECRET"
        else:
            receipt = next(part.content for message in reversed(messages) for part in reversed(message.parts)
                           if isinstance(part, ToolReturnPart))
            if calls == 2:
                assert receipt.startswith("expected_hash:")
                assert "64 lowercase hex" in receipt
                assert "caller" in receipt and "full_metadata=true if available" in receipt
                assert "SYNTHETIC_SECRET" not in receipt
                assert note.read_text(encoding="utf-8") == "before"
                args["expected_hash"] = "0" * 64
            elif calls == 3:
                assert receipt.startswith("expected_hash:")
                assert "no longer matches" in receipt
                assert "caller" in receipt and "full_metadata=true if available" in receipt
                assert "0" * 64 not in receipt
                assert note.read_text(encoding="utf-8") == "before"
                if can_read:
                    name, args = "read_file", {"path": "note.txt", "full_metadata": True}
                else:
                    args["expected_hash"] = current_hash
            elif calls == 4 and can_read:
                args["expected_hash"] = receipt["texts"][0]["hash"]
            else:
                assert note.read_text(encoding="utf-8") == "after"
                yield "checked"
                return
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f"guard-{calls}")}

    features = RuntimeFeatures("guarded-file-write", defaults={"execution": {"retain_history": True}})
    features.capability(FileSystemCapability(Workspace.load(root)))
    features.model("default", _Models(FunctionModel(stream_function=model)))
    tools = ("read_file", "write_file") if can_read else ("write_file",)
    features.agent("default", allow_tools=tools, allow_skills=(), allow_subagents=())
    async with Runtime.open("guarded-file-write", features=features, storage=PersistenceStorage.from_root(tmp_path / "state")) as runtime:
        prompt = "Update the note using a guarded write."
        if not can_read:
            prompt += f" The current hash is {current_hash}."
        execution = await runtime.agents.get().run(prompt, timeout_seconds=10)
        assert str(execution.result.status) == "SUCCEEDED", execution.result
        assert calls == (5 if can_read else 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["check_command", "stop_command"])
async def test_real_runtime_corrects_unknown_command_id(tmp_path: Path, operation: str) -> None:
    from pydantic_ai.messages import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime
    from ._runtime_test_helpers import _Models

    root = tmp_path / "workspace"
    root.mkdir()
    calls = 0
    accepted_id = None

    async def model(messages, info):
        nonlocal calls, accepted_id
        calls += 1
        if calls == 1:
            schema = next(tool.parameters_json_schema for tool in info.function_tools if tool.name == operation)
            assert schema["required"] == ["command_id"]
            assert "start_command" in schema["properties"]["command_id"]["description"]
            name, args = "start_command", {"command": "printf ready"}
        else:
            receipt = next(part.content for message in reversed(messages) for part in reversed(message.parts)
                           if isinstance(part, ToolReturnPart))
            if calls == 2:
                accepted_id = receipt.splitlines()[0].removeprefix("command_id: ")
                assert accepted_id and "command_id:" not in accepted_id
                name, args = operation, {"command_id": "SYNTHETIC_SECRET"}
            elif calls == 3:
                assert receipt.startswith("command_id:")
                assert "unknown" in receipt and "start_command" in receipt
                assert "SYNTHETIC_SECRET" not in receipt
                name, args = operation, {"command_id": accepted_id}
            else:
                assert f"command_id: {accepted_id}" in receipt
                yield "checked"
                return
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f"shell-{calls}")}

    features = workspace_features("shell-command-id", workspace=Workspace.load(root))
    features.model("default", _Models(FunctionModel(stream_function=model)))
    features.agent("default", allow_tools=("start_command", operation), allow_skills=(), allow_subagents=())
    async with Runtime.open("shell-command-id", features=features,
                            storage=PersistenceStorage.from_root(tmp_path / "state")) as runtime:
        execution = await runtime.agents.get().run("Check a local command.", timeout_seconds=10)
        assert str(execution.result.status) == "SUCCEEDED", execution.result
        assert calls == 4


@pytest.mark.asyncio
async def test_real_runtime_corrects_empty_workspace_edit_target(tmp_path: Path) -> None:
    from pydantic_ai.messages import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from linktools.ai.core import ExecutionStatus
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime
    from ._runtime_test_helpers import _Models

    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "note.txt"
    target.write_text("before suffix", encoding="utf-8")
    calls = 0

    async def model(messages, info):
        nonlocal calls
        calls += 1
        args = {"path": "note.txt", "content": "after"}
        if calls == 1:
            tool, = info.function_tools
            assert tool.name == "write_file"
            args["old_text"] = ""
        elif calls == 2:
            receipt = next(part.content for message in reversed(messages) for part in reversed(message.parts)
                           if isinstance(part, ToolReturnPart))
            assert receipt.startswith("old_text:")
            assert "nonempty" in receipt and "whole file" in receipt
            assert target.read_text(encoding="utf-8") == "before suffix"
            args["old_text"] = "before"
        else:
            assert target.read_text(encoding="utf-8") == "after suffix"
            yield "done"
            return
        yield {0: DeltaToolCall(name="write_file", json_args=json.dumps(args), tool_call_id=f"edit-{calls}")}

    features = workspace_features("empty-edit-target", workspace=Workspace.load(root))
    features.model("default", _Models(FunctionModel(stream_function=model)))
    features.agent("default", allow_tools=("write_file",), allow_skills=(), allow_subagents=())
    async with Runtime.open("empty-edit-target", features=features,
                            storage=PersistenceStorage.from_root(tmp_path / "state")) as runtime:
        result = await runtime.agents.get().run("Replace the leading word.", timeout_seconds=10)
        assert result.result.status is ExecutionStatus.SUCCEEDED, result.result
        assert calls == 3
