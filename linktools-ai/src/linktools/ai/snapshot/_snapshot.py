#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical Runtime run and portable runtime snapshot contracts."""

import asyncio
import hashlib
import json
import os
import posixpath
import shutil
import secrets
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Mapping, cast

from filelock import FileLock, Timeout
from linktools.core import environ

from ..core import (
    RUNTIME_OBJECT_STORE_ID,
    AuthorizationPolicy,
    JsonValue,
    canonical_json_bytes,
    canonical_sha256,
    validate_persistence_namespace,
    validate_tenant_id,
)
from ..errors import AIError, ErrorCode
from ..storage import (
    FilesystemMutationLock,
    FilesystemObjectStore,
    InMemoryObjectStore,
    ObjectRef,
    ObjectStore,
    read_object,
    create_sql_storage_context,
)
from ..observe.stream import await_stream_cleanup
from ..history import History
from ..persistence.snapshots import (
    parse_storage_snapshot_manifest,
    snapshot_manifest_identity,
    snapshot_manifest_usage,
    SnapshotExclusiveGuard,
    SnapshotLimits,
    snapshot_object_ref_payload as _object_ref_payload,
    snapshot_object_ref_from_payload as _object_ref_from_payload,
)
from ..persistence import PersistenceStorage, Persistence

if TYPE_CHECKING:
    from ..workspace import Workspace

_logger = environ.get_logger("ai.runtime.snapshot")


@dataclass(frozen=True, slots=True)
class SnapshotTargetInfo:
    status: str
    generation: str | None
    snapshot_digest: str


@dataclass(frozen=True, slots=True)
class RestoredSnapshot:
    snapshot_digest: str
    namespace: str
    tenant_id: str
    storage_root: Path
    workspace_root: Path | None
    generation: str

    def open_history(
        self, *, authorization: AuthorizationPolicy | None = None,
    ) -> AbstractAsyncContextManager[History]:
        """Read a restored generation under the current caller-supplied policy."""
        return _open_restored_history(self, authorization=authorization)


@asynccontextmanager
async def _open_restored_history(
    restored: RestoredSnapshot, *, authorization: AuthorizationPolicy | None,
) -> AsyncIterator[History]:
    async with Persistence.open(
        restored.namespace,
        storage=PersistenceStorage.from_root(restored.storage_root),
        tenant_id=restored.tenant_id,
        read_only=True,
    ) as persistence:
        async with History.open(persistence=persistence, authorization=authorization) as history:
            yield history


class Snapshot:
    """Offline portable snapshot publisher and local generation restorer."""

    @classmethod
    async def create(
        cls,
        *,
        persistence: Persistence,
        object_store: ObjectStore,
        workspace: "Workspace | None" = None,
        workspace_exclude_paths: Sequence[str | Path] = (),
        exclusive: SnapshotExclusiveGuard,
        limits: SnapshotLimits,
    ) -> ObjectRef:
        """Capture read-only persistence and Workspace under caller-owned quiescence.

        Known state and filesystem object paths are excluded automatically.
        Use workspace_exclude_paths for additional local paths, including custom
        object stores. These exclusions do not change persistence object export.
        """
        if not persistence.ready:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        resolved_namespace = persistence.namespace
        resolved_tenant = persistence.tenant_id
        if not isinstance(limits, SnapshotLimits):
            raise TypeError("limits must be SnapshotLimits")
        if isinstance(workspace_exclude_paths, (str, bytes)):
            raise TypeError("workspace_exclude_paths must be a sequence of paths")
        exclude_paths = tuple(workspace_exclude_paths)

        async def publish() -> ObjectRef:
            storage_ref = await persistence.export_snapshot(
                object_store=object_store,
                limits=limits,
            )
            if storage_ref.size > limits.max_bytes:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            storage_payload = await read_object(
                object_store,
                storage_ref.key,
                expected_digest=storage_ref.digest,
                expected_size=storage_ref.size,
            )
            storage_manifest = parse_storage_snapshot_manifest(storage_payload)
            storage_entries, storage_object_bytes = _storage_snapshot_usage(
                storage_manifest
            )
            workspace_entries = await _capture_workspace(
                workspace,
                storage=persistence,
                object_store=object_store,
                exclude_paths=exclude_paths,
                limits=limits,
            )
            manifest: dict[str, JsonValue] = {
                "kind": "runtime-snapshot",
                "format_version": 1,
                "namespace": resolved_namespace,
                "tenant_id": resolved_tenant,
                "storage": _object_ref_payload(storage_ref),
                "workspace": workspace_entries,
            }
            payload = canonical_json_bytes(manifest)
            workspace_count, workspace_bytes = _workspace_snapshot_usage(
                workspace_entries
            )
            if (
                storage_entries + workspace_count > limits.max_entries
                or len(payload)
                + storage_ref.size
                + storage_object_bytes
                + workspace_bytes
                > limits.max_bytes
            ):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            digest = _digest_bytes(payload)
            key = f"v1/runtime-snapshot/{digest}"
            await _put_object(object_store, key, payload)
            _logger.info(
                "runtime snapshot published: namespace=%s tenant=%s digest=%s",
                resolved_namespace,
                resolved_tenant,
                digest,
            )
            return ObjectRef(object_store.store_id, key, digest, len(payload))

        async with exclusive.offline_exclusivity():
            return await publish()

    @classmethod
    async def verify(
        cls,
        ref: ObjectRef,
        *,
        object_store: ObjectStore,
        limits: SnapshotLimits,
    ) -> None:
        manifest = await _read_manifest(ref, object_store, limits)
        storage = _object_ref_from_payload(manifest["storage"])
        if storage.size > limits.max_bytes:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        storage_payload = await read_object(
            object_store,
            storage.key,
            expected_digest=storage.digest,
            expected_size=storage.size,
        )
        storage_manifest = parse_storage_snapshot_manifest(storage_payload)
        if (
            storage_manifest.get("namespace") != manifest.get("namespace")
            or storage_manifest.get("tenant_id") != manifest.get("tenant_id")
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        storage_entries, storage_object_bytes = _storage_snapshot_usage(
            storage_manifest
        )
        storage_objects = cast(list[object], storage_manifest["objects"])

        workspace = manifest.get("workspace")
        if not isinstance(workspace, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_manifest_not_object"},
            )
        present = workspace.get("present")
        entries = workspace.get("entries")
        if (
            not isinstance(present, bool)
            or not isinstance(entries, list)
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_presence_or_entries_invalid"},
            )
        if not present and entries:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "absent_workspace_contains_entries"},
            )
        kinds = _validate_workspace_entries(entries)
        workspace_count, workspace_bytes = _workspace_snapshot_usage(workspace)
        total_bytes = (
            len(canonical_json_bytes(cast(JsonValue, manifest)))
            + storage.size
            + storage_object_bytes
            + workspace_bytes
        )
        if (
            storage_entries + workspace_count > limits.max_entries
            or total_bytes > limits.max_bytes
        ):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        for raw_object in storage_objects:
            if not isinstance(raw_object, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_snapshot", "reason": "snapshot_object_entry_not_object"},
                )
            source = _object_ref_from_payload(raw_object.get("source"))
            content = _object_ref_from_payload(raw_object.get("content"))
            if source.digest != content.digest or source.size != content.size:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "runtime_snapshot",
                        "reason": "snapshot_object_source_and_target_size_or_digest_differ",
                    },
                )
            await _verify_object(object_store, content)
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_not_object"},
                )
            if kinds[cast(str, entry["path"])] != "file":
                continue
            content = _object_ref_from_payload(entry.get("content"))
            await _verify_object(object_store, content)


    @classmethod
    async def copy(
        cls,
        ref: ObjectRef,
        source_store: ObjectStore,
        target_store: ObjectStore,
        *,
        limits: SnapshotLimits,
    ) -> ObjectRef:
        manifest = await _read_manifest(ref, source_store, limits)
        await cls.verify(ref, object_store=source_store, limits=limits)
        storage_ref = _object_ref_from_payload(manifest["storage"])
        storage_payload = await read_object(
            source_store,
            storage_ref.key,
            expected_digest=storage_ref.digest,
            expected_size=storage_ref.size,
        )
        refs = [storage_ref]
        storage_manifest = parse_storage_snapshot_manifest(storage_payload)
        storage_objects = storage_manifest.get("objects", [])
        if not isinstance(storage_objects, list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "storage_manifest_objects_not_list"},
            )
        refs.extend(
            _object_ref_from_payload(cast(Mapping[str, object], entry)["content"])
            for entry in storage_objects
            if isinstance(entry, Mapping)
        )
        raw_workspace = manifest.get("workspace")
        if not isinstance(raw_workspace, Mapping) or not isinstance(
            raw_workspace.get("entries"), list
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_manifest_or_entries_invalid"},
            )
        entries = cast(list[object], raw_workspace["entries"])
        kinds = _validate_workspace_entries(entries)
        refs.extend(
            _object_ref_from_payload(entry["content"])
            for entry in cast(list[Mapping[str, object]], entries)
            if kinds[cast(str, entry["path"])] == "file"
        )
        for item in refs:
            await _copy_object(source_store, target_store, item)
        await _copy_object(source_store, target_store, ref)
        return ObjectRef(target_store.store_id, ref.key, ref.digest, ref.size)


    @classmethod
    async def restore(
        cls,
        ref: ObjectRef,
        *,
        object_store: ObjectStore,
        target: str | Path,
        namespace: str,
        tenant_id: str,
        limits: SnapshotLimits,
        replace_policy: str = "same",
        exclusive_writer: bool = False,
        expected_generation: str | None = None,
        exclusive: SnapshotExclusiveGuard | None = None,
    ) -> RestoredSnapshot:
        if not isinstance(exclusive_writer, bool):
            raise TypeError("exclusive_writer must be a bool")
        manifest = await cls._verified_manifest(ref, object_store, limits)
        resolved_namespace = validate_persistence_namespace(namespace)
        resolved_tenant = validate_tenant_id(tenant_id)
        if (
            manifest["namespace"] != resolved_namespace
            or manifest["tenant_id"] != resolved_tenant
        ):
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        if replace_policy not in {"missing", "same", "replace"}:
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        root = Path(target).expanduser().resolve(strict=False)
        root.mkdir(parents=True, exist_ok=True)
        current_file = root / "current.json"
        current = _read_current(current_file)
        if replace_policy == "missing" and current is not None:
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
        if replace_policy == "same" and current is not None:
            if current.get("snapshot_digest") != ref.digest:
                raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
            inspection = await cls.inspect_target(
                root,
                ref,
                object_store=object_store,
                limits=limits,
            )
            if inspection.status != "matching":
                raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
            restored = _restored_runtime(root, current)
            await _require_restored_writer_profile(restored, exclusive_writer)
            return restored
        if replace_policy == "replace" and (
            expected_generation is None or exclusive is None
        ):
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)

        async def restore_generation() -> RestoredSnapshot:
            generation = secrets.token_hex(16)
            locks = root / ".runtime-snapshot-locks"
            locks.mkdir(parents=True, exist_ok=True)
            staging = root / ".staging" / generation
            async with FilesystemMutationLock(locks / f"{generation}.lock"):
                staging.mkdir(parents=True, exist_ok=False)
                (staging / ".runtime-snapshot-staging").write_text(
                    generation,
                    encoding="utf-8",
                )
                storage_root = staging / "storage"
                logical_storage_ref = _object_ref_from_payload(manifest["storage"])
                await Persistence.restore_snapshot(
                    ObjectRef(
                        object_store.store_id,
                        logical_storage_ref.key,
                        logical_storage_ref.digest,
                        logical_storage_ref.size,
                    ),
                    object_store=object_store,
                    root=storage_root,
                    limits=limits,
                    exclusive_writer=exclusive_writer,
                )
                workspace_root = await _restore_workspace(
                    manifest.get("workspace"),
                    object_store=object_store,
                    target=staging / "workspace",
                    limits=limits,
                )
                snapshot_payload = canonical_json_bytes(
                    cast(dict[str, JsonValue], manifest)
                )
                try:
                    await asyncio.to_thread(
                        (staging / "snapshot.json").write_bytes,
                        snapshot_payload,
                    )
                    await asyncio.to_thread(_fsync_tree, staging)
                except OSError as error:
                    raise AIError(
                        ErrorCode.STORAGE_UNAVAILABLE,
                        safe_details={"phase": "snapshot_filesystem", "reason": "staged_snapshot_write_or_sync_failed"},
                    ) from error
                generation_root = root / "generations" / generation
                generation_root.parent.mkdir(parents=True, exist_ok=True)
                publish_lock = locks / "publish.lock"
                published = False
                try:
                    async with FilesystemMutationLock(publish_lock):
                        latest = _read_current(current_file)
                        if replace_policy == "missing" and latest is not None:
                            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
                        if replace_policy == "same" and latest is not None:
                            if latest.get("snapshot_digest") != ref.digest:
                                raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
                            inspection = await cls.inspect_target(
                                root,
                                ref,
                                object_store=object_store,
                                limits=limits,
                            )
                            if inspection.status != "matching":
                                raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
                            restored = _restored_runtime(root, latest)
                            await _require_restored_writer_profile(restored, exclusive_writer)
                            return restored
                        if replace_policy == "replace":
                            if (
                                latest is None
                                or latest.get("generation") != expected_generation
                            ):
                                raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
                        staging.rename(generation_root)
                        try:
                            await asyncio.to_thread(
                                _fsync_directory,
                                generation_root.parent,
                            )
                            await asyncio.to_thread(_fsync_directory, root)
                        except OSError as error:
                            raise AIError(
                                ErrorCode.STORAGE_UNAVAILABLE,
                                safe_details={"phase": "snapshot_filesystem", "reason": "generation_publish_or_sync_failed"},
                            ) from error
                        value = {
                            "snapshot_digest": ref.digest,
                            "generation": generation,
                            "namespace": resolved_namespace,
                            "tenant_id": resolved_tenant,
                            "storage_root": str(generation_root / "storage"),
                            "workspace_root": (
                                None
                                if workspace_root is None
                                else str(generation_root / "workspace")
                            ),
                        }
                        try:
                            _write_current(current_file, value)
                        except AIError as error:
                            if error.code is ErrorCode.STORAGE_COMMIT_UNKNOWN:
                                published = True
                            raise
                        published = True
                        return _restored_runtime(root, value)
                finally:
                    if not published:
                        await asyncio.to_thread(
                            shutil.rmtree,
                            generation_root if generation_root.exists() else staging,
                            True,
                        )

        if replace_policy != "replace":
            return await restore_generation()
        if exclusive is None:
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
        async with exclusive.offline_exclusivity():
            return await restore_generation()

    @classmethod
    async def _verified_manifest(
        cls,
        ref: ObjectRef,
        object_store: ObjectStore,
        limits: SnapshotLimits,
    ) -> Mapping[str, object]:
        await cls.verify(ref, object_store=object_store, limits=limits)
        return await _read_manifest(ref, object_store, limits)

    @classmethod
    async def inspect_target(
        cls,
        target: str | Path,
        ref: ObjectRef,
        *,
        object_store: ObjectStore,
        limits: SnapshotLimits,
    ) -> SnapshotTargetInfo:
        await cls.verify(ref, object_store=object_store, limits=limits)
        current = _read_current(Path(target) / "current.json")
        if current is None:
            return SnapshotTargetInfo("missing", None, ref.digest)
        if current.get("snapshot_digest") != ref.digest:
            return SnapshotTargetInfo(
                "conflict",
                cast(str | None, current.get("generation")),
                ref.digest,
            )
        generation = cast(str, current.get("generation"))
        generation_root = Path(target) / "generations" / generation
        status = "matching" if generation_root.exists() else "modified"
        if status == "matching":
            try:
                generation_manifest = _read_generation_manifest(generation_root)
                if (
                    canonical_sha256(cast(JsonValue, generation_manifest))
                    != ref.digest
                ):
                    raise AIError(ErrorCode.STORAGE_CONFLICT)
                await _verify_restored_generation(
                    generation_root,
                    manifest=generation_manifest,
                    object_store=object_store,
                    limits=limits,
                )
            except AIError as error:
                if error.code not in {
                    ErrorCode.STORAGE_CONFLICT,
                    ErrorCode.STORAGE_NOT_FOUND,
                }:
                    raise
                status = "modified"
        return SnapshotTargetInfo(status, generation, ref.digest)

    @classmethod
    async def collect_temporary(cls, target: str | Path) -> int:
        target_path = Path(target).expanduser().resolve(strict=False)
        staging = target_path / ".staging"
        if not staging.is_dir():
            return 0
        removed = 0
        locks = target_path / ".runtime-snapshot-locks"
        locks.mkdir(parents=True, exist_ok=True)
        for child in staging.iterdir():
            marker = child / ".runtime-snapshot-staging"
            if not child.is_dir() or not marker.is_file():
                continue
            try:
                generation = marker.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if not generation:
                continue
            lock = FileLock(str(locks / f"{generation}.lock"), thread_local=False)
            try:
                await asyncio.to_thread(lock.acquire, timeout=0)
            except Timeout:
                continue
            try:
                if child.is_dir() and marker.is_file():
                    shutil.rmtree(child)
                    removed += 1
            finally:
                await asyncio.to_thread(lock.release)
        return removed


async def _capture_workspace(
    workspace: "Workspace | None",
    *,
    storage: "Persistence",
    object_store: ObjectStore,
    exclude_paths: Sequence[str | Path],
    limits: SnapshotLimits,
) -> dict[str, JsonValue]:
    if workspace is None:
        return {
            "present": False,
            "entries": [],
        }
    root = workspace.root.resolve()
    paths = (*storage.local_paths(), *exclude_paths)
    if isinstance(object_store, FilesystemObjectStore):
        paths = (*paths, object_store.root)
    excluded = tuple(Path(path).expanduser().resolve() for path in paths)
    if any(path == root for path in excluded):
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    entries: list[dict[str, JsonValue]] = []
    total_bytes = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = _safe_relative_path(path.relative_to(root).as_posix())
        try:
            resolved = path.resolve(strict=False)
        except RuntimeError as error:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED) from error
        if any(_is_child_or_same(resolved, item) for item in excluded):
            if path.is_symlink():
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            continue
        if len(entries) >= limits.max_entries:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

        if path.is_symlink():
            try:
                target = os.readlink(path)
                target_path = (path.parent / target).resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED) from error
            _safe_symlink_target(relative, target)
            if (
                not _is_child_or_same(target_path, root)
                or any(_is_child_or_same(target_path, item) for item in excluded)
            ):
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            entries.append({"path": relative, "symlink": target})
            continue

        if path.is_dir():
            entries.append({"path": relative, "directory": True})
            continue
        if not path.is_file():
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

        try:
            before = path.stat()
        except OSError as error:
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE,
                safe_details={"phase": "snapshot_filesystem", "reason": "source_stat_failed_before_digest"},
            ) from error
        remaining = limits.max_bytes - total_bytes
        if before.st_size > remaining:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        digest, size = await _read_file_digest(path, remaining)
        try:
            after_digest = path.stat()
        except OSError as error:
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE,
                safe_details={"phase": "snapshot_filesystem", "reason": "source_stat_failed_after_digest"},
            ) from error
        if not _same_file_snapshot(before, after_digest, size):
            raise AIError(ErrorCode.STORAGE_CONFLICT)

        key = f"v1/runtime-workspace/{digest}"
        await object_store.put(
            key,
            _file_chunks(path),
            expected_size=size,
            expected_digest=digest,
        )
        try:
            after_publish = path.stat()
        except OSError as error:
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE,
                safe_details={"phase": "snapshot_filesystem", "reason": "source_stat_failed_after_publish"},
            ) from error
        if not _same_file_snapshot(before, after_publish, size):
            raise AIError(ErrorCode.STORAGE_CONFLICT)

        total_bytes += size
        entries.append(
            {
                "path": relative,
                "mode": after_publish.st_mode & 0o111,
                "content": {
                    "store_id": RUNTIME_OBJECT_STORE_ID,
                    "key": key,
                    "digest": digest,
                    "size": size,
                },
            }
        )

    _validate_workspace_entries(entries)
    return {
        "present": True,
        "entries": entries,
    }


async def _restore_workspace(
    raw: object,
    *,
    object_store: ObjectStore,
    target: Path,
    limits: SnapshotLimits,
) -> Path | None:
    if not isinstance(raw, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_manifest_not_object"},
        )
    present = raw.get("present")
    entries = raw.get("entries")
    if (
        not isinstance(present, bool)
        or not isinstance(entries, list)
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_presence_or_entries_invalid"},
        )
    if not present:
        if entries:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "absent_workspace_contains_entries"},
            )
        return None
    if len(entries) > limits.max_entries:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    kinds = _validate_workspace_entries(entries)
    total_bytes = sum(
        _object_ref_from_payload(entry.get("content")).size
        for entry in entries
        if isinstance(entry, Mapping) and kinds[cast(str, entry["path"])] == "file"
    )
    if total_bytes > limits.max_bytes:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    target.mkdir(parents=True, exist_ok=False)

    for relative in sorted(
        (path for path, kind in kinds.items() if kind == "directory"),
        key=lambda value: (value.count("/"), value),
    ):
        (target / relative).mkdir(parents=False, exist_ok=False)

    for entry in entries:
        if not isinstance(entry, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_not_object"},
            )
        relative = cast(str, entry["path"])
        if kinds[relative] != "file":
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = _object_ref_from_payload(entry.get("content"))
        await _write_object_file(
            object_store,
            content,
            destination,
            max_bytes=limits.max_bytes,
        )
        mode = entry.get("mode", 0)
        try:
            current_mode = destination.stat().st_mode
            os.chmod(destination, (current_mode & ~0o111) | mode)
        except OSError as error:
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE,
                safe_details={"phase": "snapshot_filesystem", "reason": "restore_executable_bits_failed"},
            ) from error

    entry_by_path = {
        cast(str, entry["path"]): entry
        for entry in entries
        if isinstance(entry, Mapping)
    }
    links: list[tuple[Path, str, bool]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_not_object"},
            )
        relative = cast(str, entry["path"])
        if kinds[relative] != "symlink":
            continue
        link_target = cast(str, entry["symlink"])
        logical_target = _safe_symlink_target(relative, link_target)
        final_kind = _resolve_workspace_entry_kind(logical_target, entry_by_path, kinds)
        links.append((target / relative, link_target, final_kind == "directory"))

    for destination, link_target, target_is_directory in links:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.symlink_to(
                link_target,
                target_is_directory=target_is_directory,
            )
        except OSError as error:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED) from error

    for destination, _link_target, _target_is_directory in links:
        try:
            resolved = destination.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED) from error
        if not _is_child_or_same(resolved, target):
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    return target


def _safe_relative_path(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\x00" in value
        or "\\" in value
        or value.startswith("/")
        or value.startswith("./")
        or value.endswith("/")
        or "//" in value
    ):
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    path = PurePosixPath(value)
    parts = path.parts
    if (
        not parts
        or any(part in {"", ".", ".."} for part in parts)
        or (len(parts[0]) == 2 and parts[0][1] == ":" and parts[0][0].isalpha())
        or path.as_posix() != value
    ):
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    return value


def _safe_symlink_target(source: str, target: str) -> str:
    if (
        not isinstance(target, str)
        or not target
        or "\x00" in target
        or "\\" in target
        or target.startswith("/")
    ):
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    first = PurePosixPath(target).parts[:1]
    if first and len(first[0]) == 2 and first[0][1] == ":" and first[0][0].isalpha():
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    combined = posixpath.normpath(
        posixpath.join(posixpath.dirname(source), target)
    )
    if combined in {"", ".", ".."} or combined.startswith("../"):
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    return _safe_relative_path(combined)


def _workspace_entry_kind(entry: Mapping[str, object]) -> str:
    is_directory = entry.get("directory") is True
    has_symlink = "symlink" in entry
    has_content = "content" in entry
    if sum((is_directory, has_symlink, has_content)) != 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_kind_not_unique"},
        )
    if is_directory:
        if set(entry) - {"path", "directory"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "unexpected_workspace_directory_fields"},
            )
        return "directory"
    if has_symlink:
        if set(entry) - {"path", "symlink"}:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "unexpected_workspace_symlink_fields"},
            )
        return "symlink"
    if set(entry) - {"path", "mode", "content"}:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "unexpected_workspace_file_fields"},
        )
    mode = entry.get("mode", 0)
    if isinstance(mode, bool) or not isinstance(mode, int) or mode & ~0o111:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_file_executable_bits_invalid"},
        )
    _object_ref_from_payload(entry.get("content"))
    return "file"


def _validate_workspace_entry(entry: Mapping[str, object]) -> str:
    value = entry.get("path")
    if not isinstance(value, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_path_not_text"},
        )
    path = _safe_relative_path(value)
    kind = _workspace_entry_kind(entry)
    if kind == "symlink":
        target = entry.get("symlink")
        if not isinstance(target, str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_symlink_target_not_text"},
            )
        _safe_symlink_target(path, target)
    return kind


def _validate_workspace_entries(entries: list[object]) -> dict[str, str]:
    kinds: dict[str, str] = {}
    collision_keys: dict[str, str] = {}
    values: dict[str, Mapping[str, object]] = {}
    for raw_entry in entries:
        if not isinstance(raw_entry, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_not_object"},
            )
        kind = _validate_workspace_entry(raw_entry)
        path = cast(str, raw_entry["path"])
        if path in kinds:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        collision_key = os.path.normcase(path)
        previous = collision_keys.get(collision_key)
        if previous is not None and previous != path:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        collision_keys[collision_key] = path
        kinds[path] = kind
        values[path] = raw_entry

    for path, kind in kinds.items():
        parts = path.split("/")
        for index in range(1, len(parts)):
            parent = "/".join(parts[:index])
            parent_kind = kinds.get(parent)
            if parent_kind is None:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_parent_directory_missing"},
                )
            if parent_kind != "directory":
                raise AIError(ErrorCode.STORAGE_CONFLICT)
        if kind == "symlink":
            target = cast(str, values[path]["symlink"])
            logical_target = _safe_symlink_target(path, target)
            _resolve_workspace_entry_kind(logical_target, values, kinds)
    return kinds


def _resolve_workspace_entry_kind(
    path: str,
    entries: Mapping[str, Mapping[str, object]],
    kinds: Mapping[str, str],
) -> str:
    current = path
    seen: set[str] = set()
    while True:
        kind = kinds.get(current)
        if kind is None:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        if kind != "symlink":
            return kind
        if current in seen:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        seen.add(current)
        entry = entries[current]
        target = entry.get("symlink")
        if not isinstance(target, str):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_symlink_target_not_text"},
            )
        current = _safe_symlink_target(current, target)


async def _require_restored_writer_profile(restored: RestoredSnapshot, expected: bool) -> None:
    from sqlalchemy import URL
    from sqlalchemy.exc import SQLAlchemyError
    from sqlalchemy.ext.asyncio import create_async_engine

    path = restored.storage_root / "runtime.db"
    if not path.is_file():
        raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
    engine = create_async_engine(URL.create(
        "sqlite+aiosqlite", database=path.as_uri(), query={"mode": "ro", "uri": "true"},
    ))
    context = create_sql_storage_context(engine, owns_engine=True)
    primary_error: BaseException | None = None
    try:
        actual = await context.is_local_sqlite_source(path)
        if actual != expected:
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT, "Restored SQLite writer profile does not match")
    except (OSError, SQLAlchemyError) as error:
        primary_error = AIError(
            ErrorCode.STORAGE_UNAVAILABLE,
            safe_details={"phase": "snapshot_filesystem", "reason": "restored_sqlite_profile_read_failed"},
        )
        raise primary_error from error
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            await await_stream_cleanup(context.close(), primary_error)
        except BaseException as cleanup_error:
            if primary_error is not None:
                raise primary_error from cleanup_error
            raise


async def _verify_restored_generation(
    root: Path,
    *,
    manifest: Mapping[str, object],
    object_store: ObjectStore,
    limits: SnapshotLimits,
) -> None:
    storage_root = root / "storage"
    if not storage_root.is_dir():
        raise AIError(ErrorCode.STORAGE_CONFLICT)
    namespace = manifest.get("namespace")
    tenant_id = manifest.get("tenant_id")
    if not isinstance(namespace, str) or not isinstance(tenant_id, str):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "snapshot_manifest_namespace_or_tenant_invalid"},
        )
    probe_store = InMemoryObjectStore("snapshot-freshness")
    try:
        async with Persistence.open(
            namespace,
            storage=PersistenceStorage.from_root(storage_root),
            tenant_id=tenant_id,
            read_only=True,
        ) as restored_state:
            actual_ref = await restored_state.export_snapshot(
                object_store=probe_store,
                limits=limits,
            )
            actual_payload = await read_object(
                probe_store,
                actual_ref.key,
                expected_digest=actual_ref.digest,
                expected_size=actual_ref.size,
            )
            actual_manifest = parse_storage_snapshot_manifest(actual_payload)
            expected_ref = _object_ref_from_payload(manifest.get("storage"))
            expected_payload = await read_object(
                object_store,
                expected_ref.key,
                expected_digest=expected_ref.digest,
                expected_size=expected_ref.size,
            )
            expected_manifest = parse_storage_snapshot_manifest(expected_payload)
            if _storage_manifest_identity(actual_manifest) != _storage_manifest_identity(
                expected_manifest
            ):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
    except AIError as error:
        if error.code is ErrorCode.STORAGE_NOT_FOUND:
            raise AIError(ErrorCode.STORAGE_CONFLICT) from error
        raise

    workspace_root = root / "workspace"
    workspace = manifest.get("workspace")
    if not isinstance(workspace, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_manifest_not_object"},
        )
    present = workspace.get("present")
    expected = workspace.get("entries")
    if (
        not isinstance(present, bool)
        or not isinstance(expected, list)
    ):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_presence_or_entries_invalid"},
        )
    if not present:
        if expected or workspace_root.exists():
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        return
    if not workspace_root.is_dir():
        raise AIError(ErrorCode.STORAGE_CONFLICT)

    kinds = _validate_workspace_entries(expected)
    expected_by_path = {
        cast(str, entry["path"]): entry
        for entry in expected
        if isinstance(entry, Mapping)
    }
    actual = {
        path.relative_to(workspace_root).as_posix(): path
        for path in workspace_root.rglob("*")
    }
    if set(actual) != set(expected_by_path):
        raise AIError(ErrorCode.STORAGE_CONFLICT)
    if len(actual) > limits.max_entries:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)

    total_bytes = 0
    for relative, entry in expected_by_path.items():
        path = actual[relative]
        kind = kinds[relative]
        if kind == "directory":
            if path.is_symlink() or not path.is_dir():
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            continue
        if kind == "symlink":
            if not path.is_symlink() or os.readlink(path) != entry["symlink"]:
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            try:
                resolved = path.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise AIError(ErrorCode.STORAGE_CONFLICT) from error
            if not _is_child_or_same(resolved, workspace_root):
                raise AIError(ErrorCode.STORAGE_CONFLICT)
            continue
        if path.is_symlink() or not path.is_file():
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        content = _object_ref_from_payload(entry.get("content"))
        total_bytes += content.size
        if total_bytes > limits.max_bytes:
            raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
        digest, size = await _read_file_digest(path, content.size)
        if digest != content.digest or size != content.size:
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        mode = entry.get("mode", 0)
        if path.stat().st_mode & 0o111 != mode:
            raise AIError(ErrorCode.STORAGE_CONFLICT)


def _read_generation_manifest(root: Path) -> Mapping[str, object]:
    try:
        payload = (root / "snapshot.json").read_bytes()
        value = json.loads(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "generation_manifest_read_or_decode_failed"},
        ) from error
    if not isinstance(value, Mapping) or value.get("kind") != "runtime-snapshot":
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    return value


def _storage_manifest_identity(
    manifest: Mapping[str, object],
) -> str:
    return snapshot_manifest_identity(manifest)


def _storage_snapshot_usage(manifest: Mapping[str, object]) -> tuple[int, int]:
    return snapshot_manifest_usage(manifest)


def _workspace_snapshot_usage(
    workspace: Mapping[str, object],
) -> tuple[int, int]:
    entries = workspace.get("entries")
    if not isinstance(entries, list):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "workspace_entries_not_list"},
        )
    total_bytes = 0
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "workspace_entry_not_object"},
            )
        if "content" in entry:
            total_bytes += _object_ref_from_payload(entry["content"]).size
    return len(entries), total_bytes


def _same_file_snapshot(before: os.stat_result, after: os.stat_result, size: int) -> bool:
    return (
        before.st_size == size
        and after.st_size == size
        and before.st_mtime_ns == after.st_mtime_ns
        and before.st_ino == after.st_ino
    )


async def _file_chunks(path: Path):
    handle = await asyncio.to_thread(path.open, "rb")
    try:
        while True:
            chunk = await asyncio.to_thread(handle.read, 1024 * 1024)
            if not chunk:
                return
            yield chunk
    finally:
        await asyncio.to_thread(handle.close)


async def _verify_object(store: ObjectStore, ref: ObjectRef) -> None:
    digest = hashlib.sha256()
    size = 0
    async for chunk in store.open(ref.key):
        if not isinstance(chunk, bytes) or not chunk:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "snapshot_object_reader_returned_invalid_chunk"},
            )
        size += len(chunk)
        if size > ref.size:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "runtime_snapshot", "reason": "snapshot_object_exceeds_declared_size"},
            )
        digest.update(chunk)
    if size != ref.size or digest.hexdigest() != ref.digest:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "snapshot_object_size_or_digest_mismatch"},
        )


async def _copy_object(
    source: ObjectStore,
    target: ObjectStore,
    ref: ObjectRef,
) -> None:
    if source is target:
        return
    await target.put(
        ref.key,
        source.open(ref.key),
        expected_size=ref.size,
        expected_digest=ref.digest,
    )


async def _write_object_file(
    store: ObjectStore,
    ref: ObjectRef,
    path: Path,
    *,
    max_bytes: int,
) -> None:
    if ref.size > max_bytes:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    digest = hashlib.sha256()
    size = 0
    handle = await asyncio.to_thread(path.open, "wb")
    try:
        async for chunk in store.open(ref.key):
            if not isinstance(chunk, bytes) or not chunk:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={
                        "phase": "runtime_snapshot",
                        "reason": "snapshot_object_reader_returned_invalid_chunk",
                    },
                )
            size += len(chunk)
            if size > ref.size or size > max_bytes:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            digest.update(chunk)
            await asyncio.to_thread(handle.write, chunk)
        await asyncio.to_thread(handle.flush)
        await asyncio.to_thread(os.fsync, handle.fileno())
    finally:
        await asyncio.to_thread(handle.close)
    if size != ref.size or digest.hexdigest() != ref.digest:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "restored_object_size_or_digest_mismatch"},
        )


async def _read_file_digest(path: Path, limit: int) -> tuple[str, int]:
    try:
        return await asyncio.to_thread(_read_file_digest_sync, path, limit)
    except OSError as error:
        raise AIError(
            ErrorCode.STORAGE_UNAVAILABLE,
            safe_details={"phase": "snapshot_filesystem", "reason": "source_digest_read_failed"},
        ) from error


def _read_file_digest_sync(path: Path, limit: int) -> tuple[str, int]:
    size = 0
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
            digest.update(chunk)
    return digest.hexdigest(), size


def _is_child_or_same(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


async def _read_manifest(
    ref: ObjectRef,
    object_store: ObjectStore,
    limits: SnapshotLimits,
) -> Mapping[str, object]:
    if not isinstance(limits, SnapshotLimits):
        raise TypeError("limits must be SnapshotLimits")
    if ref.store_id != object_store.store_id:
        raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
    if ref.size > limits.max_bytes:
        raise AIError(ErrorCode.SNAPSHOT_UNSUPPORTED)
    payload = await read_object(
        object_store,
        ref.key,
        expected_digest=ref.digest,
        expected_size=ref.size,
    )
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "snapshot_manifest_not_utf8_json"},
        ) from error
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "snapshot_manifest_not_object"},
        )
    if value.get("kind") != "runtime-snapshot":
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
    _require_snapshot_format_version(value.get("format_version"))
    return value


def _require_snapshot_format_version(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "snapshot_format_version_invalid"},
        )
    if value != 1:
        raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)


def _digest_bytes(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


async def _one_chunk(value: bytes):
    yield value


async def _put_object(object_store: ObjectStore, key: str, value: bytes) -> None:
    digest = _digest_bytes(value)
    current = await object_store.stat(key)
    if current is not None:
        if current.digest != digest or current.size != len(value):
            raise AIError(ErrorCode.STORAGE_CONFLICT)
        await read_object(
            object_store,
            key,
            expected_digest=digest,
            expected_size=len(value),
        )
        return
    await object_store.put(
        key,
        _one_chunk(value),
        expected_size=len(value),
        expected_digest=digest,
    )


def _read_current(path: Path) -> Mapping[str, object] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "current_generation_pointer_read_or_decode_failed"},
        ) from error
    if not isinstance(value, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "runtime_snapshot", "reason": "current_generation_pointer_not_object"},
        )
    return value


def _write_current(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    try:
        _write_bytes_durable(temporary, payload.encode("utf-8"))
        os.replace(temporary, path)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise AIError(
            ErrorCode.STORAGE_UNAVAILABLE,
            safe_details={"phase": "snapshot_filesystem", "reason": "generation_pointer_write_or_replace_failed"},
        ) from error
    try:
        _fsync_directory(path.parent)
    except OSError as error:
        raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "snapshot_current_pointer"}) from error


def _write_bytes_durable(path: Path, value: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    for directory, _directory_names, file_names in os.walk(root, topdown=False):
        base = Path(directory)
        for name in file_names:
            path = base / name
            if path.is_symlink():
                continue
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        _fsync_directory(base)


def _restored_runtime(root: Path, value: Mapping[str, object]) -> RestoredSnapshot:
    return RestoredSnapshot(
        cast(str, value["snapshot_digest"]),
        cast(str, value["namespace"]),
        cast(str, value["tenant_id"]),
        Path(cast(str, value["storage_root"])),
        (
            None
            if value.get("workspace_root") is None
            else Path(cast(str, value["workspace_root"]))
        ),
        cast(str, value["generation"]),
    )


__all__ = [
    "RestoredSnapshot",
    "Snapshot",
    "SnapshotExclusiveGuard",
    "SnapshotLimits",
    "SnapshotTargetInfo",
]
