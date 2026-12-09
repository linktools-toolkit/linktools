#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-file-generation validation at the existing read owner boundary."""

import asyncio
import hashlib
from pathlib import Path
from typing import BinaryIO

import pytest

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.workspace import (
    LocalWorkspaceBackend,
    WorkspaceOperationRejected,
    WorkspaceReadPolicy,
)


async def _read(backend: LocalWorkspaceBackend, operation: str):
    if operation == "inspect":
        return await backend.inspect_file("source.yaml")
    if operation == "text":
        return await backend.read_text("source.yaml", offset=1, limit=1)
    if operation == "binary":
        return await backend.read_bytes("source.yaml", max_bytes=1024)
    return await backend.search_text("second", path="source.yaml")


@pytest.mark.parametrize("operation", ["inspect", "text", "binary", "search"])
def test_validator_rejection_is_not_search_no_matches(tmp_path: Path, operation: str) -> None:
    (tmp_path / "source.yaml").write_text("first\nsecond\n", encoding="utf-8")

    def reject(path: str, resource: str | None, stream: BinaryIO) -> None:
        assert (path, resource) == ("source.yaml", None)
        assert stream.read(5) == b"first"
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"reason": "source_unverified"})

    async def run() -> None:
        backend = LocalWorkspaceBackend(tmp_path, read_policy=WorkspaceReadPolicy(("**",), read_validator=reject))
        try:
            with pytest.raises(WorkspaceOperationRejected) as raised:
                await _read(backend, operation)
            assert raised.value.code is ErrorCode.REQUEST_FIELD_INVALID
            assert raised.value.safe_details == {"reason": "source_unverified"}
            assert raised.value.retryable is False
        finally:
            await backend.close()

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["inspect", "text", "binary", "search"])
@pytest.mark.parametrize("mutation", ["replace", "same_inode"])
def test_state_captured_before_validator_and_checked_after_output(tmp_path: Path, operation: str, mutation: str) -> None:
    target = tmp_path / "source.yaml"
    target.write_text("first\nsecond\n", encoding="utf-8")

    def mutate(path: str, resource: str | None, stream: BinaryIO) -> None:
        assert stream.read() == b"first\nsecond\n"
        if mutation == "replace":
            replacement = tmp_path / "new.yaml"
            replacement.write_text("first\nSECRET\n", encoding="utf-8")
            replacement.replace(target)
        else:
            with target.open("r+b") as writer:
                writer.write(b"first\nSECRET\n")

    async def run() -> None:
        backend = LocalWorkspaceBackend(tmp_path, read_policy=WorkspaceReadPolicy(("**",), read_validator=mutate))
        try:
            if operation == "search":
                # Existing search partial-coverage semantics remain unchanged;
                # changed-file data is never included in its returned rows.
                result = await _read(backend, operation)
                assert "SECRET" not in result
                assert "source.yaml:2:" not in result
                assert "incomplete" in result
            else:
                with pytest.raises(AIError) as raised:
                    await _read(backend, operation)
                assert raised.value.code is ErrorCode.STORAGE_CONFLICT
        finally:
            await backend.close()

    asyncio.run(run())


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r", "\u0085", "\u2028", "\u2029"])
def test_validator_restores_position_and_preserves_unicode_page_semantics(tmp_path: Path, ending: str) -> None:
    text = ending.join(["first", "second 中文", "third"])
    (tmp_path / "source.yaml").write_bytes(text.encode())
    calls = []

    def validate(path: str, resource: str | None, stream: BinaryIO) -> None:
        calls.append((path, resource))
        assert stream.read(1024) == text.encode()

    async def run() -> None:
        baseline = LocalWorkspaceBackend(tmp_path)
        guarded = LocalWorkspaceBackend(tmp_path, read_policy=WorkspaceReadPolicy(("**",), read_validator=validate))
        try:
            for operation in ("inspect", "text", "binary", "search"):
                assert await _read(guarded, operation) == await _read(baseline, operation)
            first = await guarded.read_text("source.yaml", limit=1)
            if first.get("next_cursor"):
                assert await guarded.read_text("source.yaml", cursor=first["next_cursor"]) == await baseline.read_text("source.yaml", cursor=first["next_cursor"])
            assert len(calls) >= 5
        finally:
            await guarded.close()
            await baseline.close()

    asyncio.run(run())


@pytest.mark.asyncio
async def test_full_text_metadata_counts_mixed_line_endings_across_blocks(tmp_path: Path) -> None:
    block = 64 * 1024
    source = (
        b"\n" * (block - 1) + b"\r"
        + b"\n" + b"x" * (block - 3) + b"\xe2\x80"
        + b"\xa8\xff\r\n" + "\u0085\u2029\v\f\x1c\x1d\x1e尾".encode()
    )
    (tmp_path / "source.txt").write_bytes(source)
    backend = LocalWorkspaceBackend(tmp_path)
    try:
        preview = await backend.read_text("source.txt", limit=2)
        result = await backend.read_text("source.txt", limit=2, full_metadata=True)
        assert result["total_lines"] == len(source.decode("utf-8", errors="replace").splitlines())
        assert result["hash"] == hashlib.sha256(source).hexdigest()
        assert result["bytes_read"] == preview["bytes_read"] + len(source)
    finally:
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["whole", "partial", "search", "binary"])
@pytest.mark.parametrize("reject", [False, True])
async def test_real_runtime_filesystem_uses_validator_before_tool_result(tmp_path: Path, kind: str, reject: bool) -> None:
    import json
    from pydantic_ai.messages import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from linktools.ai.capability import FileSystemCapability
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime, RuntimeFeatures
    from linktools.ai.workspace import Workspace
    from ._runtime_test_helpers import _Models

    root = tmp_path / "workspace"
    root.mkdir()
    field = "https://example.invalid/key?token=SYNTHETIC_SECRET" if reject else "company"
    value = json.dumps({field: "safe company", "count": 17}, indent=2)
    (root / "source.yaml").write_text(value, encoding="utf-8")
    validations = []
    calls = []

    def validate(path: str, resource: str | None, stream: BinaryIO) -> None:
        validations.append((path, resource))
        assert stream.read(4096).decode() == value
        if reject:
            raise WorkspaceOperationRejected(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"reason": "source_unverified"})

    def factory(path: Path, *, resources=()):
        return LocalWorkspaceBackend(path, resources=resources, read_policy=WorkspaceReadPolicy(("source.yaml",), read_validator=validate))

    async def model(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            name = "read_file"
            args = {"path": "source.yaml"}
            if kind == "partial":
                args.update(offset=1, limit=1)
            elif kind == "binary":
                args["as_file"] = True
            elif kind == "search":
                name = "search_files"
                args["pattern"] = "safe company"
            yield {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id="read")}
        else:
            returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
            assert returns
            rendered = str([p.content for p in returns])
            if reject:
                assert "safe company" not in rendered
                assert "SYNTHETIC_SECRET" not in str(messages)
                assert "example.invalid" not in str(messages)
                expected = (
                    "The search_files arguments are invalid. Use a valid regular expression, "
                    "a valid workspace path, and a relative include_glob when provided."
                    if kind == "search" else
                    "The read_file arguments are invalid. Use a non-negative offset and a positive "
                    "limit; if the offset is past the file, retry from an earlier offset."
                )
                assert returns[-1].content == expected
            else:
                assert "source.yaml" in rendered
                if kind != "binary":
                    assert "safe company" in rendered
            yield "checked"

    features = RuntimeFeatures("read-validator", workspace_factory=factory, defaults={"execution": {"retain_history": True}})
    features.capability(FileSystemCapability(Workspace.load(root)))
    features.model("default", _Models(FunctionModel(stream_function=model)))
    features.agent("default", allow_tools=("read_file", "search_files"), allow_skills=(), allow_subagents=())
    async with Runtime.open("read-validator", features=features, storage=PersistenceStorage.from_root(tmp_path / "state")) as runtime:
        execution = await runtime.agents.get().run("Read the requested source.", timeout_seconds=10)
        assert str(execution.result.status) == "SUCCEEDED", execution.result
        assert len(calls) == 2
        assert validations and all(item == ("source.yaml", None) for item in validations)


def test_authorization_precedes_validator_and_page_budget_is_unchanged(tmp_path: Path) -> None:
    (tmp_path / "source.yaml").write_bytes(b"first\nsecond\nthird\n" * 100)
    (tmp_path / "private.yaml").write_text("not authorized")
    calls = []

    def validate(path: str, resource: str | None, stream: BinaryIO) -> None:
        calls.append(path)
        assert stream.read(5) == b"first"

    async def run() -> None:
        policy = WorkspaceReadPolicy(("source.yaml",), read_validator=validate)
        guarded = LocalWorkspaceBackend(tmp_path, read_policy=policy)
        baseline = LocalWorkspaceBackend(tmp_path)
        try:
            with pytest.raises(AIError) as raised:
                await guarded.read_text("private.yaml")
            assert raised.value.code is ErrorCode.AUTHORIZATION_DENIED
            assert calls == []
            result = await guarded.read_text("./source.yaml", max_read_bytes=17)
            assert result == await baseline.read_text("source.yaml", max_read_bytes=17)
            assert calls == ["source.yaml"]
            for backend in (guarded, baseline):
                with pytest.raises(AIError) as limited:
                    await backend.read_text("source.yaml", full_metadata=True, max_read_bytes=17)
                assert limited.value.code is ErrorCode.REQUEST_FIELD_INVALID
                assert limited.value.safe_details == {"reason": "scan_byte_limit"}
        finally:
            await guarded.close()
            await baseline.close()

    asyncio.run(run())


@pytest.mark.asyncio
@pytest.mark.parametrize("name,field,value,reason", [
    ("search_files", "pattern", "(SYNTHETIC_SECRET", "invalid regular expression"),
    ("search_files", "include_glob", "/SYNTHETIC_SECRET", "invalid relative glob"),
    ("list_files", "include_glob", "/SYNTHETIC_SECRET", "invalid relative glob"),
])
async def test_real_runtime_search_and_listing_identify_invalid_filter(
    tmp_path: Path, name: str, field: str, value: str, reason: str,
) -> None:
    import json
    from pydantic_ai.messages import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from linktools.ai.capability import FileSystemCapability
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime, RuntimeFeatures
    from linktools.ai.workspace import Workspace
    from ._runtime_test_helpers import _Models

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "source.txt").write_text("needle\n", encoding="utf-8")
    calls = 0

    async def model(messages, info):
        nonlocal calls
        calls += 1
        args = {"pattern": "needle"} if name == "search_files" else {}
        if calls == 1:
            schema = next(tool.parameters_json_schema for tool in info.function_tools if tool.name == name)
            assert schema.get("required", []) == (["pattern"] if name == "search_files" else [])
            assert schema["properties"][field]["description"]
        else:
            results = [part.content for message in messages for part in message.parts
                       if isinstance(part, ToolReturnPart) and part.tool_name == name]
            if calls == 2:
                assert "source.txt" in results[-1]
                args[field] = value
            elif calls == 3:
                receipt = results[-1]
                assert receipt.startswith(f"{field}: ")
                assert reason in receipt
                assert "retry" in receipt
                assert "SYNTHETIC_SECRET" not in receipt
            else:
                assert "source.txt" in results[-1]
                yield "checked"
                return
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=f"call-{calls}")}

    features = RuntimeFeatures("file-filters", defaults={"execution": {"retain_history": True}})
    features.capability(FileSystemCapability(Workspace.load(root)))
    features.model("default", _Models(FunctionModel(stream_function=model)))
    features.agent("default", allow_tools=(name,), allow_skills=(), allow_subagents=())
    async with Runtime.open("file-filters", features=features, storage=PersistenceStorage.from_root(tmp_path / "state")) as runtime:
        execution = await runtime.agents.get().run("Find the requested source.", timeout_seconds=10)
        assert str(execution.result.status) == "SUCCEEDED", execution.result
        assert calls == 4


@pytest.mark.asyncio
async def test_real_runtime_reads_next_page_after_cursor_offset_error(tmp_path: Path) -> None:
    import json
    from pydantic_ai.messages import ToolReturnPart
    from pydantic_ai.models.function import DeltaToolCall, FunctionModel
    from linktools.ai.capability import FileSystemCapability
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.runtime import Runtime, RuntimeFeatures
    from linktools.ai.workspace import Workspace
    from ._runtime_test_helpers import _Models

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "source.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    calls, cursor = 0, None

    async def model(messages, info):
        nonlocal calls, cursor
        calls += 1
        args = {"path": "source.txt", "limit": 1}
        if calls == 1:
            schema = next(tool.parameters_json_schema for tool in info.function_tools if tool.name == "read_file")
            assert "next_cursor" in schema["properties"]["cursor"]["description"]
        else:
            receipt = next(part.content for message in reversed(messages) for part in reversed(message.parts)
                           if isinstance(part, ToolReturnPart) and part.tool_name == "read_file")
            if calls == 2:
                page = receipt["texts"][0]
                assert page["content"].strip() == "one"
                cursor = page["next_cursor"]
                assert cursor
                args.update(cursor=cursor, offset=0)
            elif calls == 3:
                assert receipt.startswith("offset:")
                assert "Omit offset" in receipt
                assert cursor not in receipt
                args["cursor"] = cursor
            else:
                page = receipt["texts"][0]
                assert page["content"].strip() == "two"
                assert page["offset"] == 1
                yield "checked"
                return
        yield {0: DeltaToolCall(name="read_file", json_args=json.dumps(args), tool_call_id=f"page-{calls}")}

    features = RuntimeFeatures("file-pages", defaults={"execution": {"retain_history": True}})
    features.capability(FileSystemCapability(Workspace.load(root)))
    features.model("default", _Models(FunctionModel(stream_function=model)))
    features.agent("default", allow_tools=("read_file",), allow_skills=(), allow_subagents=())
    async with Runtime.open("file-pages", features=features, storage=PersistenceStorage.from_root(tmp_path / "state")) as runtime:
        execution = await runtime.agents.get().run("Read the next line.", timeout_seconds=10)
        assert str(execution.result.status) == "SUCCEEDED", execution.result
        assert calls == 4
