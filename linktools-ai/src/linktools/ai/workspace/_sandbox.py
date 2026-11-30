#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filesystem and process execution boundary."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, runtime_checkable

from ..asset import AssetStoreReader, AssetVersionRef
from ..core import JsonValue
from ..errors import AIError, ErrorCode, ErrorDiagnostics
from ._root import validate_workspace_path

if TYPE_CHECKING:
    from ..asset import AssetMaterializer


class WorkspaceOperationRejected(AIError):
    """Prove that one sandbox operation was rejected before external effect."""

    def __init__(
        self,
        code: ErrorCode,
        message: str = "",
        *,
        safe_details: Mapping[str, Any] | None = None,
        diagnostics: ErrorDiagnostics | None = None,
    ) -> None:
        super().__init__(
            code,
            message,
            retryable=False,
            safe_details=safe_details,  # type: ignore[arg-type]
            diagnostics=diagnostics,
        )

    @classmethod
    def from_error(cls, error: AIError) -> "WorkspaceOperationRejected":
        if isinstance(error, cls):
            return error
        return cls(
            error.code,
            str(error),
            safe_details=error.safe_details,
            diagnostics=error.diagnostics,
        )


@dataclass(frozen=True, slots=True)
class WorkspaceResource:
    """One read-only directory or set of existing files exposed to a session.

    When files is supplied, source locates that set; it does not grant access
    to other files in the directory. File access remains subject to read policy.
    """

    id: str
    source: Path | None = None
    files: Mapping[str, Path] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.id, str)
            or not self.id
            or not self.id.strip()
        ):
            raise ValueError("sandbox resource id is invalid")
        try:
            self.id.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise ValueError("sandbox resource id is invalid") from error
        source = self.source
        if source is not None:
            if not isinstance(source, Path):
                raise TypeError("sandbox resource source must be a Path")
            if not source.is_absolute() or not source.is_dir() or source.is_symlink():
                raise ValueError(
                    "sandbox resource source must be an absolute directory"
                )
        files = self.files
        if files is not None:
            if not isinstance(files, Mapping) or not files:
                raise ValueError("sandbox resource files must be a non-empty mapping")
            normalized: dict[str, Path] = {}
            for relative, path in files.items():
                try:
                    validate_workspace_path(relative)
                except (TypeError, ValueError) as error:
                    raise ValueError("sandbox resource file path is invalid") from error
                if relative == "." or not isinstance(path, Path):
                    raise ValueError("sandbox resource file path is invalid")
                if not path.is_absolute() or not path.is_file() or path.is_symlink():
                    raise ValueError("sandbox resource file source is invalid")
                if source is not None:
                    try:
                        expected = source.joinpath(
                            *PurePosixPath(relative).parts
                        ).resolve(strict=True)
                    except (OSError, RuntimeError) as error:
                        raise ValueError(
                            "sandbox resource file does not match source"
                        ) from error
                    if expected != path.resolve():
                        raise ValueError(
                            "sandbox resource file does not match source"
                        )
                normalized[relative] = path
            object.__setattr__(self, "files", MappingProxyType(normalized))
        if source is None and files is None:
            raise ValueError("sandbox resource requires a source or files")

    @classmethod
    async def from_asset_versions(
        cls,
        resource_id: str,
        reader: AssetStoreReader,
        files: Mapping[str, AssetVersionRef],
        *,
        executable_bits: Mapping[str, int] | None = None,
        materializer: "AssetMaterializer | None" = None,
    ) -> "WorkspaceResource | None":
        """Expose pinned files, optionally materializing a non-native package."""
        if not files:
            return None
        ordered = tuple(sorted(files.items()))
        for relative, ref in ordered:
            try:
                validate_workspace_path(relative)
            except (TypeError, ValueError) as error:
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                    "phase": "sandbox_asset_materialization", "reason": "invalid_resource_relative_path",
                    "exception_type": type(error).__name__,
                }) from error
            if relative == "." or not isinstance(ref, AssetVersionRef):
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                    "phase": "sandbox_asset_materialization", "reason": "invalid_resource_reference",
                })
        refs = tuple(ref for _relative, ref in ordered)
        paths = await reader.local_paths(tuple(ref.key for ref in refs))
        if any(path is None for path in paths):
            if materializer is None:
                return None
            materialized = await materializer.materialize(
                reader, files, executable_bits=executable_bits
            )
            return cls(resource_id, materialized.root, materialized.files)
        if await reader.resolve_versions(tuple(ref.key for ref in refs)) != refs:
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
        await reader.read_versions(refs)
        local: dict[str, Path] = {}
        roots: set[Path] = set()
        for (relative, _ref), path in zip(ordered, paths, strict=True):
            if path is None:
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                    "phase": "sandbox_asset_materialization", "reason": "local_resource_path_missing",
                })
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise AIError(ErrorCode.STORAGE_UNAVAILABLE, safe_details={
                    "phase": "sandbox_asset_materialization", "reason": "resource_path_resolution_failed",
                    "exception_type": type(error).__name__,
                }) from error
            if not resolved.is_file():
                raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={
                    "phase": "sandbox_asset_materialization", "reason": "resource_path_not_regular_file",
                })
            if executable_bits is not None:
                expected = executable_bits.get(relative)
                try:
                    mode = resolved.stat().st_mode & 0o111
                except OSError as error:
                    raise AIError(ErrorCode.STORAGE_UNAVAILABLE, safe_details={
                        "phase": "sandbox_asset_materialization", "reason": "executable_bits_read_failed",
                        "exception_type": type(error).__name__,
                    }) from error
                if expected is None or mode != expected:
                    raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
            local[relative] = resolved
            root = path
            for _part in PurePosixPath(relative).parts:
                root = root.parent
            try:
                roots.add(root.resolve(strict=True))
            except (OSError, RuntimeError) as error:
                raise AIError(ErrorCode.STORAGE_UNAVAILABLE, safe_details={
                    "phase": "sandbox_asset_materialization", "reason": "resource_root_resolution_failed",
                    "exception_type": type(error).__name__,
                }) from error
        if executable_bits is not None and set(executable_bits) != set(local):
            raise AIError(ErrorCode.STORAGE_INTEGRITY_ERROR, safe_details={
                "phase": "sandbox_asset_materialization", "reason": "executable_bits_key_set_mismatch",
            })
        source = next(iter(roots)) if len(roots) == 1 else None
        if source is not None:
            for relative, path in local.items():
                try:
                    actual = source.joinpath(
                        *PurePosixPath(relative).parts
                    ).resolve(strict=True)
                except (OSError, RuntimeError):
                    source = None
                    break
                if actual != path:
                    source = None
                    break
        if source is None and materializer is not None:
            materialized = await materializer.materialize(
                reader, files, executable_bits=executable_bits
            )
            return cls(resource_id, materialized.root, materialized.files)
        return cls(resource_id, source, local)


@dataclass(frozen=True, slots=True)
class WorkspaceReadPolicy:
    """Root-relative read rules shared by supported sandbox backends.

    A trusted, synchronous read_validator may inspect the owned binary stream
    after its initial file state is captured, before any output is produced.
    Arguments are the authorized logical path, resource key, and stream. It
    must not retain/close/write the stream; it owns a bounded validation budget.
    The backend restores the stream position and checks file state afterwards.
    Validation rejection is not an empty search result. Backends that cannot
    run this in-process policy must reject it rather than silently discard it.
    """

    readable_paths: tuple[str, ...]
    resource_paths: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    read_validator: Callable[[str, str | None, BinaryIO], None] | None = field(
        default=None, compare=False, repr=False,
    )

    def __post_init__(self) -> None:
        if self.read_validator is not None and not callable(self.read_validator):
            raise TypeError("read_validator must be callable")
        if isinstance(self.readable_paths, (str, bytes, bytearray)):
            raise TypeError("readable_paths must be a sequence")
        readable = tuple(self.readable_paths)
        normalized = tuple(_normalize_read_pattern(value) for value in readable)
        if not isinstance(self.resource_paths, Mapping):
            raise TypeError("resource_paths must be a mapping")
        resources: dict[str, tuple[str, ...]] = {}
        for key, values in self.resource_paths.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("resource policy key is invalid")
            if isinstance(values, (str, bytes, bytearray)):
                raise TypeError("resource policy paths must be a sequence")
            values = tuple(values)
            resources[key] = tuple(_normalize_read_pattern(value) for value in values)
        object.__setattr__(self, "readable_paths", normalized)
        object.__setattr__(self, "resource_paths", MappingProxyType(resources))

    def allows(self, path: str, *, resource_key: str | None = None) -> bool:
        """Return whether one normalized path may be read."""
        parts = _read_path_parts(path)
        patterns = self._patterns(resource_key)
        return any(_match_path(pattern, parts) for pattern in patterns)

    def may_descend(self, path: str, *, resource_key: str | None = None) -> bool:
        """Return whether a directory may be traversed for visible children."""
        parts = _read_path_parts(path)
        patterns = self._patterns(resource_key)
        return any(_may_match_descendant(pattern, parts) for pattern in patterns)

    def _patterns(self, resource_key: str | None) -> tuple[tuple[str, ...], ...]:
        if resource_key is None:
            return tuple(tuple(value.split("/")) for value in self.readable_paths)
        return tuple(
            tuple(value.split("/"))
            for value in self.resource_paths.get(resource_key, ())
        )


@runtime_checkable
class SupportsFileTools(Protocol):
    """Optional bounded and structured operations used by the custom file tools."""

    async def canonicalize_path(self, path: str) -> str: ...

    async def read_bytes(
        self, path: str, *, max_bytes: int | None = None,
        expected_state: str | None = None,
    ) -> bytes: ...

    async def inspect_file(
        self, path: str, *, max_bytes: int | None = None,
    ) -> Mapping[str, JsonValue]:
        """Return bounded file facts and an opaque mutable-file state token."""
        ...

    async def read_text(
        self, path: str, *, offset: int | None = None, limit: int | None = None,
        cursor: str | None = None, full_metadata: bool = False,
        max_bytes: int | None = None, max_read_bytes: int | None = None,
    ) -> Mapping[str, JsonValue]:
        """Return a bounded preview; full hash and total lines are explicit."""
        ...

    async def list_files(self, path: str = ".", *, include_glob: str = "*") -> str: ...

    async def search_text(
        self, pattern: str, *, path: str = ".", include_glob: str | None = None,
    ) -> str: ...


    async def write_file(
        self,
        path: str,
        content: str,
        *,
        old_text: "str | None" = None,
        expected_hash: "str | None" = None,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class WorkspaceResourcePath:
    """One file path inside a resource explicitly granted to a process."""

    resource_id: str
    path: str

    def __post_init__(self) -> None:
        if not isinstance(self.resource_id, str) or not self.resource_id:
            raise ValueError("sandbox resource id is invalid")
        try:
            validate_workspace_path(self.path)
        except (TypeError, ValueError) as error:
            raise ValueError("sandbox resource path is invalid") from error
        if self.path == ".":
            raise ValueError("sandbox resource path must name a file")


class WorkspaceStdioProcess(Protocol):
    async def write_stdin(self, data: bytes) -> None: ...

    async def read_stdout(self, max_bytes: int = 65536) -> bytes: ...

    async def close_stdin(self) -> None: ...

    async def close(self) -> None: ...


@runtime_checkable
class SupportsCommandJobs(Protocol):
    """Command jobs owned and closed by the same workspace environment."""

    async def run_command(self, command: str, *, timeout_seconds: float | None = None) -> str: ...
    async def start_command(self, command: str) -> str: ...
    async def check_command(self, command_id: str) -> str: ...
    async def stop_command(self, command_id: str) -> str: ...


@runtime_checkable
class SupportsResources(Protocol):
    def resource_path(self, resource_id: str) -> str | None: ...


@runtime_checkable
class SupportsClose(Protocol):
    async def close(self) -> None: ...


def _normalize_stdio_environment(
    value: "Mapping[str, str] | None",
) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    result: dict[str, str] = {}
    for key, item in value.items():
        if (
            not isinstance(key, str)
            or not key
            or "=" in key
            or "\x00" in key
            or not isinstance(item, str)
            or "\x00" in item
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        result[key] = item
    return result


def _stdio_resource_root(
    resource_id: str | None,
    resources: Sequence[WorkspaceResource],
) -> Path | None:
    if resource_id is None:
        return None
    if not isinstance(resource_id, str) or not resource_id:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    resource = next((item for item in resources if item.id == resource_id), None)
    if resource is None or resource.source is None:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    source = resource.source
    try:
        root = source.resolve(strict=True)
        if not source.is_absolute() or source.is_symlink() or not root.is_dir():
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        for relative, path in (resource.files or {}).items():
            expected = root.joinpath(*PurePosixPath(relative).parts).resolve(
                strict=True
            )
            actual = path.resolve(strict=True)
            if (
                expected != actual
                or not expected.is_relative_to(root)
                or not expected.is_file()
            ):
                raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    except (OSError, RuntimeError) as error:
        raise AIError(ErrorCode.SANDBOX_UNAVAILABLE) from error
    return root


@runtime_checkable
class SupportsStdio(Protocol):
    def stdio_execution_policy(self) -> Mapping[str, JsonValue]: ...

    async def open_stdio_process(
        self,
        command: str,
        args: "Sequence[str | WorkspaceResourcePath]" = (),
        *,
        resources: "Sequence[WorkspaceResource]" = (),
        environment: "Mapping[str, str] | None" = None,
        cwd_resource_id: str | None = None,
    ) -> WorkspaceStdioProcess:
        """Start in the Workspace or one explicitly granted resource root."""
        ...


def normalize_workspace_input_path(path: str) -> str:
    """Normalize one logical workspace-relative POSIX path."""
    if not isinstance(path, str) or "\x00" in path or "\\" in path:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    try:
        path.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error
    if path == "":
        return "."
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    if path.lower().startswith("file:"):
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
    parts: list[str] = []
    for part in path.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        parts.append(part)
    normalized = "." if not parts else "/".join(parts)
    try:
        return validate_workspace_path(normalized)
    except ValueError as error:
        raise AIError(ErrorCode.REQUEST_FIELD_INVALID) from error


def _normalize_read_pattern(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("read policy pattern is invalid")
    if value.startswith("/") or "//" in value:
        raise ValueError("read policy pattern is invalid")
    parts = value.split("/")
    if any(not part or part in {".", ".."} for part in parts):
        raise ValueError("read policy pattern is invalid")
    return value


def _read_path_parts(path: str) -> tuple[str, ...]:
    if not isinstance(path, str) or path in {"", "."}:
        return ()
    if path.startswith("/") or "\\" in path:
        raise ValueError("read policy path is invalid")
    parts = tuple(path.split("/"))
    if any(not part or part in {".", ".."} for part in parts):
        raise ValueError("read policy path is invalid")
    return parts


def _match_path(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    if pattern[0] == "**":
        return _match_path(pattern[1:], path) or (
            bool(path) and _match_path(pattern, path[1:])
        )
    return bool(path) and _match_segment(pattern[0], path[0]) and _match_path(
        pattern[1:], path[1:]
    )


def _may_match_descendant(
    pattern: tuple[str, ...],
    path: tuple[str, ...],
) -> bool:
    if not path:
        return bool(pattern)
    if _match_path(pattern, path):
        return True
    if not pattern:
        return False
    if pattern[0] == "**":
        return _may_match_descendant(pattern[1:], path) or (
            bool(path) and _may_match_descendant(pattern, path[1:])
        )
    return _match_segment(pattern[0], path[0]) and _may_match_descendant(
        pattern[1:], path[1:]
    )


def _match_segment(pattern: str, value: str) -> bool:
    rows = len(pattern) + 1
    columns = len(value) + 1
    table = [[False] * columns for _ in range(rows)]
    table[0][0] = True
    for row, character in enumerate(pattern, 1):
        for column in range(columns):
            if character == "*":
                table[row][column] = table[row - 1][column] or (
                    column > 0 and table[row][column - 1]
                )
            elif column > 0 and (
                character == "?" or character == value[column - 1]
            ):
                table[row][column] = table[row - 1][column - 1]
    return table[-1][-1]


__all__ = [
    "WorkspaceOperationRejected", "WorkspaceResource", "WorkspaceResourcePath",
    "WorkspaceReadPolicy", "WorkspaceStdioProcess", "SupportsFileTools", "SupportsStdio",
    "SupportsResources", "SupportsClose", "SupportsCommandJobs", "normalize_workspace_input_path",
]
