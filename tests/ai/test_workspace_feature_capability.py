#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Explicit Workspace registration, per-run binding, and listing semantics."""
from ._runtime_test_helpers import model_features

import asyncio
from pathlib import Path

import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import CombinedCapability
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.test import TestModel

from linktools.ai.capability import (
    COMMAND_JOBS, FILE_TOOLS, AgentContext, AgentServices, FileSystemCapability, ShellCapability,
)
from linktools.ai.core import Principal, PromptLimits
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.workspace import LocalWorkspaceBackend, Workspace

from .test_explicit_runtime_features import _FeatureModels


@pytest.mark.asyncio
async def test_workspace_capability_is_the_only_workspace_registration(tmp_path: Path) -> None:
    workspace = Workspace.load(tmp_path)
    features = RuntimeFeatures("workspace")
    assert (await features.resolve()).workspace is None
    with pytest.raises(TypeError):
        RuntimeFeatures("workspace", workspace=workspace)
    capability = FileSystemCapability(workspace)
    with pytest.raises(AIError) as invalid:
        features.capability(capability, scope="agent")
    assert invalid.value.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID
    assert not (await features.resolve()).contributions
    features.capability(capability, scope="runtime")
    capture = await features.resolve()
    assert capture.workspace is workspace
    assert {item.id for item in capture.contributions if item.kind == "tool"} == {
        tool.name for tool in capability.tool_definitions()
    }
    replacement = Workspace.load(tmp_path / "replacement")
    features.capability(FileSystemCapability(replacement), scope="runtime")
    current = await features.resolve()
    assert current.workspace is replacement
    assert capture.workspace is workspace
    assert tuple((item.kind, item.id, item.revision) for item in current.contributions) == tuple(
        (item.kind, item.id, item.revision) for item in capture.contributions
    )
    competing = FileSystemCapability(workspace)
    competing.id = "other.filesystem"
    with pytest.raises(AIError) as conflict:
        features.capability(competing, scope="runtime")
    assert conflict.value.code is ErrorCode.CAPABILITY_CONFLICT
    assert (await features.resolve()).workspace is replacement


@pytest.mark.asyncio
async def test_filesystem_capability_uses_each_invocation_backend(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("first", "second")]
    for path in paths:
        path.mkdir()
        (path / f"{path.name}.txt").write_text("hello", encoding="utf-8")
    sessions = [LocalWorkspaceBackend(path) for path in paths]
    await asyncio.gather(*(session.working_dir() for session in sessions))
    try:
        template = FileSystemCapability(Workspace.load(tmp_path))
        capability = template.for_runtime(
            ("list_files",), limits=PromptLimits(), model_binding=None,
            bounded_previews=False, wrap_toolset=lambda toolset: toolset,
        )
        agent = Agent(TestModel(call_tools=["list_files"]), capabilities=[capability])
        results = await asyncio.gather(*(agent.run(
            "list files",
            deps=AgentContext(
                app=None, principal=Principal("test", "tenant", "service"),
                namespace="workspace", session_id=None, execution_id=path.name,
                session_metadata={}, services=AgentServices().with_service(FILE_TOOLS, session),
            ),
        ) for path, session in zip(paths, sessions)))
        for path, result in zip(paths, results):
            listing, = (
                part.content for message in result.all_messages()
                for part in message.parts if isinstance(part, ToolReturnPart)
            )
            assert f"{path.name}.txt" in listing
            other = next(other.name for other in paths if other != path)
            assert f"{other}.txt" not in listing
        empty = template.for_backend((), backend=None)
        assert empty.get_toolset() is None and empty.get_instructions() is None
        with pytest.raises(AIError) as unconfigured:
            template.get_toolset()
        assert unconfigured.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
    finally:
        await asyncio.gather(*(session.close() for session in sessions))


@pytest.mark.asyncio
async def test_native_wrapped_workspace_has_one_selected_tool_per_run(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello", encoding="utf-8")
    template = FileSystemCapability(Workspace.load(tmp_path))
    features = RuntimeFeatures("wrapped")
    features.capability(CombinedCapability([template.prefix_tools("prefix")], id="workspace.bundle"), scope="runtime")
    features.agent("default", allow_tools=("list_files",), allow_capabilities=())
    models = _FeatureModels(TestModel(call_tools=["prefix_list_files"]))
    async with Persistence.open('workspace-native', storage=PersistenceStorage.in_memory()) as persistence_79, Runtime.open(persistence=persistence_79, features=model_features(models, features)) as runtime:
        first, second = await asyncio.gather(
            runtime.agents.get().run("list files", timeout_seconds=10),
            runtime.agents.get().run("list files", timeout_seconds=10),
        )
        for result in (first.result, second.result):
            assert result.status.value == "SUCCEEDED"
            assert "hello.txt" in str(result.output)
    with pytest.raises(AIError):
        template.get_toolset()


@pytest.mark.asyncio
async def test_list_files_omits_unknown_mime_without_hiding_entries(tmp_path: Path) -> None:
    (tmp_path / "known.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "untyped.zzz_no_known_mime").write_bytes(b"\x00\x01")
    (tmp_path / "directory").mkdir()
    session = LocalWorkspaceBackend(tmp_path)
    await session.working_dir()
    try:
        capability = FileSystemCapability(Workspace.load(tmp_path)).for_backend(("list_files",), backend=session)
        listing = await capability.get_toolset().tools["list_files"].function(None)
        rows = {row.split("  ")[0]: row.split("  ") for row in listing.splitlines()}
        assert rows["known.txt"] == ["known.txt", "file", "5", "text/plain", "extension"]
        assert rows["untyped.zzz_no_known_mime"] == ["untyped.zzz_no_known_mime", "file", "2"]
        assert rows["directory"][1] == "directory" and len(rows["directory"]) == 3
        assert "unknown" not in listing and "application/octet-stream" not in listing
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ("deny", "ask"))
async def test_prefixed_workspace_write_still_checks_original_tool_policy(tmp_path: Path, decision: str) -> None:
    from pydantic_ai.exceptions import ApprovalRequired
    from pydantic_ai.tools import RunContext
    from pydantic_ai.usage import RunUsage
    from linktools.ai.capability import ToolCallFailed
    from linktools.ai.runtime._tool_boundary import BoundaryToolset, managed_tool_descriptor_from_metadata
    from linktools.ai.workspace import ToolPermissionPolicy, ToolPermissionRule

    session = LocalWorkspaceBackend(tmp_path)
    await session.working_dir()
    try:
        template = FileSystemCapability(Workspace.load(tmp_path))
        declarations = {tool.name: tool for tool in template.tool_definitions()}
        def wrap(toolset):
            return BoundaryToolset(
                (toolset,), {"write_file": managed_tool_descriptor_from_metadata(declarations["write_file"].metadata)},
                id="workspace-policy", workspace_backend=session,
                permission_policy=ToolPermissionPolicy((ToolPermissionRule(decision, tool_name="write_file"),)),
            )
        capability = template.for_runtime(
            ("write_file",), limits=PromptLimits(), model_binding=None,
            bounded_previews=False, wrap_toolset=wrap,
        )
        toolset = capability.prefix_tools("files").get_toolset()
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id="run", tool_call_id="call")
        tools = await toolset.get_tools(ctx)
        with pytest.raises(ToolCallFailed if decision == "deny" else ApprovalRequired) as denied:
            await toolset.call_tool("files_write_file", {"path": "new.txt", "content": "must not write"}, ctx, tools["files_write_file"])
        assert not (tmp_path / "new.txt").exists()
        if decision == "ask":
            assert denied.value.metadata["linktools"]["canonical_args"]["path"] == "new.txt"
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cycle", (False, True))
async def test_workspace_boundary_dispatches_captured_leaf_without_following_wrapper_chain(tmp_path: Path, cycle: bool) -> None:
    from dataclasses import replace
    from pydantic_ai.tools import RunContext
    from pydantic_ai.toolsets import FunctionToolset, WrapperToolset
    from pydantic_ai.usage import RunUsage
    from linktools.ai.runtime._tool_boundary import BoundaryToolset, managed_tool_descriptor_from_metadata

    session = LocalWorkspaceBackend(tmp_path)
    await session.working_dir()
    try:
        template = FileSystemCapability(Workspace.load(tmp_path))
        raw = template.for_backend(("list_files",), backend=session).get_toolset()
        declaration = next(tool for tool in template.tool_definitions() if tool.name == "list_files")
        boundary = BoundaryToolset((raw,), {"list_files": managed_tool_descriptor_from_metadata(declaration.metadata)}, id="workspace-owner", workspace_backend=session)
        ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), run_id="run", tool_call_id="call")
        tools = await boundary.get_tools(ctx)
        foreign = WrapperToolset(FunctionToolset())
        if cycle:
            foreign.wrapped = foreign
        assert await boundary.call_tool(
            "list_files", {}, ctx, replace(tools["list_files"], toolset=foreign),
        ) == "(empty directory)"
        unrelated = BoundaryToolset((), {}, id="unrelated", workspace_backend=session)
        with pytest.raises(AIError) as denied:
            await unrelated.call_tool("list_files", {}, ctx, tools["list_files"])
        assert denied.value.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID
    finally:
        await session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [(), ("list_files",), ("run_command",), ("list_files", "run_command")])
async def test_workspace_runtime_registers_only_selected_services(tmp_path: Path, selected: tuple[str, ...]) -> None:
    observed = []

    async def probe(ctx: AgentContext[None]) -> str:
        files = ctx.services.get(FILE_TOOLS)
        commands = ctx.services.get(COMMAND_JOBS)
        observed.append((files is not None, commands is not None, files is commands))
        return "done"

    features = RuntimeFeatures("workspace-services")
    features.capability(FileSystemCapability(Workspace.load(tmp_path)), scope="runtime")
    features.capability(ShellCapability(), scope="runtime")
    features.tool(probe, effect_policy="none")
    features.agent("default", allow_tools=("probe", *selected))
    models = _FeatureModels(TestModel(call_tools=["probe"]))
    async with (
        Persistence.open("workspace-services", storage=PersistenceStorage.in_memory()) as persistence,
        Runtime.open(persistence=persistence, features=model_features(models, features)) as runtime,
    ):
        outcome = await runtime.agents.get().run("check selected services", timeout_seconds=10)
        assert outcome.result.status.value == "SUCCEEDED"

    files = "list_files" in selected
    commands = "run_command" in selected
    assert observed == [(files, commands, files == commands)]
