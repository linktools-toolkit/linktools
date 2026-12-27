#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime snapshot publication race regression coverage."""

import asyncio
import json
from pathlib import Path

import pytest

from linktools.ai.persistence import Persistence, PersistenceStorage

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.snapshot import Snapshot, SnapshotTargetInfo
from linktools.ai.persistence.snapshots import SnapshotLimits
from linktools.ai.snapshot import _snapshot as snapshot_module
from linktools.ai.storage import InMemoryObjectStore, ObjectRef


@pytest.mark.asyncio
async def test_same_snapshot_concurrent_restore_publishes_one_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryObjectStore("snapshot")
    storage_ref = ObjectRef("runtime", "storage", "a" * 64, 0)
    snapshot_ref = ObjectRef("snapshot", "snapshot", "b" * 64, 0)
    manifest = {
        "kind": "runtime-snapshot",
        "format_version": 1,
        "namespace": "namespace",
        "tenant_id": "tenant",
        "storage": {
            "store_id": storage_ref.store_id,
            "key": storage_ref.key,
            "digest": storage_ref.digest,
            "size": storage_ref.size,
        },
        "workspace": {"present": False, "entries": []},
        "metadata": {},
    }
    ready = asyncio.Event()
    arrivals = 0

    async def verified_manifest(
        cls,
        ref: ObjectRef,
        object_store,
        limits: SnapshotLimits,
    ):
        del cls, ref, object_store, limits
        return manifest

    async def restore_storage(
        cls,
        ref: ObjectRef,
        *,
        object_store,
        root: str | Path,
        limits: SnapshotLimits,
        exclusive_writer: bool = False,
    ) -> None:
        nonlocal arrivals
        del cls, ref, object_store, limits
        async with Persistence.open("namespace", storage=PersistenceStorage.from_root(root, exclusive_writer=exclusive_writer), tenant_id="tenant"):
            pass
        arrivals += 1
        if arrivals == 2:
            ready.set()
        await ready.wait()

    async def inspect_target(
        cls,
        target: str | Path,
        ref: ObjectRef,
        *,
        object_store,
        limits: SnapshotLimits,
    ) -> SnapshotTargetInfo:
        del cls, target, object_store, limits
        return SnapshotTargetInfo("matching", None, ref.digest)

    monkeypatch.setattr(
        Snapshot,
        "_verified_manifest",
        classmethod(verified_manifest),
    )
    monkeypatch.setattr(
        Persistence,
        "restore_snapshot",
        classmethod(restore_storage),
    )
    monkeypatch.setattr(
        Snapshot,
        "_inspect_verified_target",
        classmethod(inspect_target),
    )

    target = tmp_path / "runtime"
    first, second = await asyncio.gather(
        Snapshot.restore(
            snapshot_ref,
            object_store=store,
            target=target,
            namespace="namespace",
            tenant_id="tenant",
            limits=SnapshotLimits(max_entries=100, max_bytes=1024 * 1024),
        ),
        Snapshot.restore(
            snapshot_ref,
            object_store=store,
            target=target,
            namespace="namespace",
            tenant_id="tenant",
            limits=SnapshotLimits(max_entries=100, max_bytes=1024 * 1024),
        ),
    )

    assert first.generation == second.generation
    generations = tuple((target / "generations").iterdir())
    assert len(generations) == 1
    staging = target / ".staging"
    assert not staging.exists() or not tuple(staging.iterdir())


@pytest.mark.asyncio
async def test_collect_temporary_skips_active_restore_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryObjectStore("snapshot")
    storage_ref = ObjectRef("runtime", "storage", "a" * 64, 0)
    snapshot_ref = ObjectRef("snapshot", "snapshot", "b" * 64, 0)
    manifest = {
        "kind": "runtime-snapshot",
        "format_version": 1,
        "namespace": "namespace",
        "tenant_id": "tenant",
        "storage": {
            "store_id": storage_ref.store_id,
            "key": storage_ref.key,
            "digest": storage_ref.digest,
            "size": storage_ref.size,
        },
        "workspace": {"present": False, "entries": []},
        "metadata": {},
    }
    entered = asyncio.Event()
    release = asyncio.Event()

    async def verified_manifest(
        cls,
        ref: ObjectRef,
        object_store,
        limits: SnapshotLimits,
    ):
        del cls, ref, object_store, limits
        return manifest

    async def restore_storage(
        cls,
        ref: ObjectRef,
        *,
        object_store,
        root: str | Path,
        limits: SnapshotLimits,
        exclusive_writer: bool = False,
    ) -> None:
        del cls, ref, object_store, limits
        async with Persistence.open("namespace", storage=PersistenceStorage.from_root(root, exclusive_writer=exclusive_writer), tenant_id="tenant"):
            pass
        entered.set()
        await release.wait()

    monkeypatch.setattr(
        Snapshot,
        "_verified_manifest",
        classmethod(verified_manifest),
    )
    monkeypatch.setattr(
        Persistence,
        "restore_snapshot",
        classmethod(restore_storage),
    )

    target = tmp_path / "runtime"
    restoring = asyncio.create_task(
        Snapshot.restore(
            snapshot_ref,
            object_store=store,
            target=target,
            namespace="namespace",
            tenant_id="tenant",
            limits=SnapshotLimits(max_entries=100, max_bytes=1024 * 1024),
        )
    )
    await entered.wait()

    assert await Snapshot.collect_temporary(target) == 0

    release.set()
    restored = await restoring
    assert restored.generation
    assert len(tuple((target / "generations").iterdir())) == 1


@pytest.mark.asyncio
async def test_current_pointer_commit_unknown_keeps_published_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryObjectStore("snapshot")
    storage_ref = ObjectRef("runtime", "storage", "a" * 64, 0)
    snapshot_ref = ObjectRef("snapshot", "snapshot", "b" * 64, 0)
    manifest = {
        "kind": "runtime-snapshot",
        "format_version": 1,
        "namespace": "namespace",
        "tenant_id": "tenant",
        "storage": {
            "store_id": storage_ref.store_id,
            "key": storage_ref.key,
            "digest": storage_ref.digest,
            "size": storage_ref.size,
        },
        "workspace": {"present": False, "entries": []},
        "metadata": {},
    }

    async def verified_manifest(
        cls,
        ref: ObjectRef,
        object_store,
        limits: SnapshotLimits,
    ):
        del cls, ref, object_store, limits
        return manifest

    async def restore_storage(
        cls,
        ref: ObjectRef,
        *,
        object_store,
        root: str | Path,
        limits: SnapshotLimits,
        exclusive_writer: bool = False,
    ) -> None:
        del cls, ref, object_store, limits
        async with Persistence.open("namespace", storage=PersistenceStorage.from_root(root, exclusive_writer=exclusive_writer), tenant_id="tenant"):
            pass

    monkeypatch.setattr(
        Snapshot,
        "_verified_manifest",
        classmethod(verified_manifest),
    )
    monkeypatch.setattr(
        Persistence,
        "restore_snapshot",
        classmethod(restore_storage),
    )

    target = tmp_path / "runtime"
    original_fsync_directory = snapshot_module._fsync_directory

    def fail_current_directory_sync(path: Path) -> None:
        if path == target and (target / "current.json").is_file():
            raise OSError("directory fsync failed")
        original_fsync_directory(path)

    monkeypatch.setattr(
        snapshot_module,
        "_fsync_directory",
        fail_current_directory_sync,
    )

    with pytest.raises(AIError) as raised:
        await Snapshot.restore(
            snapshot_ref,
            object_store=store,
            target=target,
            namespace="namespace",
            tenant_id="tenant",
            limits=SnapshotLimits(max_entries=100, max_bytes=1024 * 1024),
        )

    assert raised.value.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
    current = json.loads((target / "current.json").read_text(encoding="utf-8"))
    generation = target / "generations" / current["generation"]
    assert generation.is_dir()
    assert (generation / "snapshot.json").is_file()
