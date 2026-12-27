#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Raw file AssetStore backed by StorageOverlay."""

import asyncio
import base64
import binascii
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from linktools.core import environ

from ..core import (
    JsonValue,
    Page,
    canonical_json_bytes,
    canonical_sha256,
    validate_idempotency_key,
    validate_page_limit,
)
from ..errors import AIError, ErrorCode
from ..storage import (
    CacheBackend,
    StorageBatchResult,
    StorageChange,
    StorageDeleteResult,
    StorageEntryRevision,
    StorageEntryStatus,
    StorageOverlay,
    StorageResetResult,
    StorageRevision,
    StorageLocatedInfo,
    StorageWriteState,
    StorageValueValidator,
)
from ..storage import ObjectRef, ObjectStore, read_object
from ._domain import AssetBackend, AssetInfo, AssetKey, AssetVersionRef

_logger = environ.get_logger("ai.asset.store")
_SNAPSHOT_VERSION = 1


@runtime_checkable
class _LocalPathAssetBackend(Protocol):
    def local_path(self, key: AssetKey) -> Path: ...


@runtime_checkable
class AssetStoreReader(Protocol):
    """Read-only AssetStore operations used by declaration captures."""

    async def current_revision(self) -> StorageRevision: ...

    async def get(self, key: AssetKey) -> "bytes | None": ...

    async def get_many(
        self,
        keys: Sequence[AssetKey],
    ) -> "tuple[bytes | None, ...]": ...

    async def local_paths(
        self,
        keys: Sequence[AssetKey],
    ) -> "tuple[Path | None, ...]": ...

    async def capture_metadata(self) -> "tuple[AssetInfo, ...]": ...

    async def resolve_versions(
        self,
        keys: Sequence[AssetKey],
    ) -> "tuple[AssetVersionRef, ...]": ...

    async def read_versions(
        self,
        refs: Sequence[AssetVersionRef],
    ) -> "tuple[bytes, ...]":
        """Return one byte value per reference, verifying each size and digest."""
        ...


@runtime_checkable
class RetainedAssetReader(Protocol):
    """Verify versions whose owner retains bytes independently of current heads.

    The host keeps that owner available for the execution's recovery lifetime.
    This operation does not copy resources or create a new retention lifecycle.
    """

    async def require_retained_versions(
        self, refs: Sequence[AssetVersionRef],
    ) -> tuple[bytes, ...]: ...


@runtime_checkable
class _RetainedAssetBackend(Protocol):
    @property
    def retains_versions(self) -> bool: ...


class AssetContentCache:
    """Bind a borrowed cache backend to immutable Asset metadata and bytes."""

    def __init__(self, backend: CacheBackend) -> None:
        self.backend = backend

    def cache_key(self, key: AssetKey, info: AssetInfo) -> str:
        return ":".join(
            (
                "asset",
                key.kind,
                key.id,
                str(info.revision.value),
                info.digest,
            )
        )

    def to_cache(self, value: bytes) -> bytes:
        return hashlib.sha256(value).digest() + value

    def from_cache(self, value: bytes) -> bytes:
        if len(value) < 32 or value[:32] != hashlib.sha256(value[32:]).digest():
            raise ValueError("asset cache payload is invalid")
        return value[32:]


class _AssetValueValidator:
    def __init__(
        self, validator: StorageValueValidator[AssetKey, bytes, AssetInfo] | None,
    ) -> None:
        self._validator = validator

    def validate_value(self, key: AssetKey, value: bytes, info: AssetInfo) -> None:
        if len(value) != info.size or hashlib.sha256(value).hexdigest() != info.digest:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "version_content_digest_or_size_mismatch"},
            )
        if self._validator is not None:
            self._validator.validate_value(key, value, info)


@dataclass(slots=True)
class _AssetVersionRead:
    task: asyncio.Task[bytes] | None = None
    readers: int = 0


class AssetStore:
    """Expose Asset files without interpreting their contents."""

    def __init__(
        self,
        storage: "StorageOverlay[AssetKey, bytes, AssetInfo]",
    ) -> None:
        """Create a raw Asset file store from one storage overlay."""
        if not isinstance(storage, StorageOverlay):
            raise TypeError("storage must be StorageOverlay")
        if any(not isinstance(backend, AssetBackend) for backend in storage.backends):
            raise TypeError("AssetStore backends must implement AssetBackend")
        if not isinstance(storage.validator, _AssetValueValidator):
            storage.validator = _AssetValueValidator(storage.validator)
        self._storage = storage
        self._version_flights: dict[tuple[int, AssetVersionRef], _AssetVersionRead] = {}
        self._version_reads: set[asyncio.Future[None]] = set()
        self._ready = False
        self._closing = False
        self._closed = False
        self._exclusive_owner: object | None = None

    @property
    def ready(self) -> bool:
        """Return whether storage initialization completed successfully."""
        return self._ready

    @property
    def atomic_batch(self) -> bool:
        """Return whether the underlying storage commits batches atomically."""
        return self._storage.atomic_batch

    async def current_revision(self) -> StorageRevision:
        """Return the current effective storage revision."""
        self._ensure_ready()
        return await self._storage.current_revision()

    def claim_ownership(self, owner: object) -> bool:
        """Claim this store for one lifecycle owner without initializing it."""
        if self._exclusive_owner is not None:
            return False
        self._exclusive_owner = owner
        return True

    async def close_owned(self, owner: object) -> None:
        """Close only for the owning declaration; retain ownership on failure."""
        if self._exclusive_owner is not None and self._exclusive_owner is owner:
            await self.close()
            self._exclusive_owner = None

    async def initialize(self) -> None:
        """Initialize configured storage backends before serving requests."""
        if self._closed or self._closing:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if self._ready:
            return
        try:
            await self._storage.initialize()
        except BaseException:
            self._closing = True
            raise
        self._ready = True
        _logger.debug("asset store initialized")

    async def close(self) -> None:
        """Close this store and every backend initialized by its overlay."""
        if self._closed:
            return
        if not self._ready and not self._closing:
            return
        self._closing = True
        self._ready = False
        cancelled = False
        while self._version_reads:
            try:
                await asyncio.wait(tuple(self._version_reads))
            except asyncio.CancelledError:
                cancelled = True
        await self._storage.close()
        self._closing = False
        self._closed = True
        _logger.debug("asset store closed")
        if cancelled:
            raise asyncio.CancelledError

    async def stat(self, key: AssetKey) -> "AssetInfo | None":
        """Return current effective file metadata and status."""
        self._ensure_ready()
        return await self._storage.stat(key)

    async def get(self, key: AssetKey) -> "bytes | None":
        """Return current file bytes, or None when no file is visible."""
        self._ensure_ready()
        return await self._storage.get(key)

    async def get_many(self, keys: "Sequence[AssetKey]") -> "tuple[bytes | None, ...]":
        """Return current file bytes in the same order as the requested keys."""
        self._ensure_ready()
        return await self._storage.get_many(keys)

    async def local_paths(
        self,
        keys: "Sequence[AssetKey]",
    ) -> "tuple[Path | None, ...]":
        """Return effective native file paths from one storage metadata read."""
        self._ensure_ready()
        locations = await self._storage.locate_many(keys)
        result: list[Path | None] = []
        for key, location in zip(keys, locations, strict=True):
            if (
                location is None
                or location.info.status is not StorageEntryStatus.NORMAL
                or not isinstance(location.backend, _LocalPathAssetBackend)
            ):
                result.append(None)
                continue
            result.append(location.backend.local_path(key))
        return tuple(result)

    async def put(
        self,
        key: AssetKey,
        value: bytes,
        *,
        expected_revision: "StorageEntryRevision | None" = None,
        metadata: "Mapping[str, JsonValue] | None" = None,
    ) -> AssetInfo:
        """Store one file with an optional current-revision check."""
        self._ensure_ready()
        result = await self._storage.put(
            key,
            bytes(value),
            expected_revision=expected_revision,
            metadata=metadata,
        )
        _logger.debug(
            "asset file put: kind=%s id=%s revision=%s changed=%s",
            key.kind,
            key.id,
            result.entry_revision,
            result.changed,
        )
        return result.info

    async def delete(
        self,
        key: AssetKey,
        *,
        expected_revision: "StorageEntryRevision | None" = None,
        metadata: "Mapping[str, JsonValue] | None" = None,
    ) -> "StorageDeleteResult[AssetKey]":
        """Delete one file with an optional current-revision check."""
        self._ensure_ready()
        result = await self._storage.delete(
            key,
            expected_revision=expected_revision,
            metadata=metadata,
        )
        _logger.debug(
            "asset file delete: kind=%s id=%s deleted=%s",
            key.kind,
            key.id,
            result.deleted,
        )
        return result

    async def reset(
        self,
        key: AssetKey,
        *,
        expected_revision: "StorageEntryRevision | None" = None,
        metadata: "Mapping[str, JsonValue] | None" = None,
    ) -> "StorageResetResult[AssetKey]":
        """Reset one file so a lower read layer becomes effective."""
        self._ensure_ready()
        result = await self._storage.reset(
            key,
            expected_revision=expected_revision,
            metadata=metadata,
        )
        _logger.debug(
            "asset file reset: kind=%s id=%s reset=%s",
            key.kind,
            key.id,
            result.reset,
        )
        return result

    async def apply_batch(
        self,
        changes: "Sequence[StorageChange[AssetKey, bytes]]",
        *,
        expected_revision: "StorageRevision | None" = None,
        idempotency_key: "str | None" = None,
    ) -> "StorageBatchResult[AssetInfo, AssetKey]":
        """Apply one atomic Asset batch, optionally with durable idempotency."""
        self._ensure_ready()
        if not self.atomic_batch:
            raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
        request_digest = None
        if idempotency_key is not None:
            validate_idempotency_key(idempotency_key)
            request_digest = _batch_request_digest(changes, expected_revision)
        result = await self._storage.apply_batch(
            changes,
            expected_revision=expected_revision,
            idempotency_key=idempotency_key,
            request_digest=request_digest,
        )
        if idempotency_key is not None and (
            result.idempotency_key != idempotency_key
            or result.request_digest != request_digest
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "batch_result_request_identity_mismatch"},
            )
        return result

    async def batch_result(
        self,
        idempotency_key: str,
    ) -> "StorageBatchResult[AssetInfo, AssetKey] | None":
        """Read a writer-owned committed batch receipt."""
        self._ensure_ready()
        validate_idempotency_key(idempotency_key)
        return await self._storage.batch_result(idempotency_key)

    async def write_states(
        self,
        keys: "Sequence[AssetKey]",
    ) -> "Mapping[AssetKey, StorageWriteState[AssetInfo]]":
        """Return effective and writer-local state for raw Asset keys."""
        self._ensure_ready()
        return await self._storage.write_states(keys)

    async def list_info(
        self,
        *,
        kind: "str | None" = None,
        prefix: "str | None" = None,
        cursor: "str | None" = None,
        limit: int = 100,
    ) -> "Page[AssetInfo]":
        """Page active file metadata by kind and key prefix."""
        self._ensure_ready()
        limit = validate_page_limit(limit)
        values = [
            info
            for info in await self._storage.list_info()
            if info.status is StorageEntryStatus.NORMAL
            and (kind is None or info.key.kind == kind)
            and (prefix is None or info.key.id.startswith(prefix))
        ]
        ordered = tuple(sorted(values, key=lambda info: (info.key.kind, info.key.id)))
        revision = await self._storage.current_revision()
        start = _cursor_start(cursor, revision, kind, prefix, ordered)
        selected = ordered[start : start + limit]
        next_key = (
            selected[-1].key
            if selected and start + len(selected) < len(ordered)
            else None
        )
        return Page(selected, _make_cursor(revision, kind, prefix, next_key))

    async def capture_metadata(self) -> "tuple[AssetInfo, ...]":
        """Capture one stable set of active metadata for a freeze operation."""
        self._ensure_ready()
        values = await self._storage.list_info()
        return tuple(
            sorted(
                (
                    info
                    for info in values
                    if info.status is StorageEntryStatus.NORMAL
                ),
                key=lambda info: (info.key.kind, info.key.id),
            )
        )

    async def resolve_versions(
        self,
        keys: Sequence[AssetKey],
    ) -> "tuple[AssetVersionRef, ...]":
        """Resolve current effective Assets to immutable version references."""
        self._ensure_ready()
        requested = tuple(keys)
        locations = await self._storage.locate_many(requested)
        result: list[AssetVersionRef] = []
        for key, location in zip(requested, locations, strict=True):
            if location is None or location.info.status is not StorageEntryStatus.NORMAL:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            info = location.info
            result.append(
                AssetVersionRef(
                    key,
                    location.layer,
                    info.revision,
                    info.digest,
                    info.size,
                )
            )
        return tuple(result)

    async def read_versions(
        self,
        refs: Sequence[AssetVersionRef],
    ) -> "tuple[bytes, ...]":
        """Read referenced Asset bytes and verify their size and digest."""
        self._ensure_ready()
        completed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._version_reads.add(completed)
        try:
            values: list[bytes] = []
            for ref in refs:
                if not isinstance(ref, AssetVersionRef):
                    raise TypeError("refs must contain AssetVersionRef values")
                if ref.layer_id == "primary":
                    backend = self._storage.primary
                else:
                    matches = tuple(
                        layer.backend
                        for layer in self._storage.layers
                        if layer.id == ref.layer_id
                    )
                    if len(matches) != 1:
                        raise AIError(ErrorCode.ASSET_VERSION_LAYER_UNKNOWN)
                    backend = matches[0]
                values.append(await self._read_version(backend, ref))
            return tuple(values)
        finally:
            self._version_reads.discard(completed)
            completed.set_result(None)

    async def require_retained_versions(
        self, refs: Sequence[AssetVersionRef],
    ) -> tuple[bytes, ...]:
        """Read exact versions only from layers that retain historical bytes.

        In-memory backends retain bytes for their own lifetime. The host must
        preserve or reopen the same history owner for durable execution recovery.
        Directory-backed versions must first be published to a retaining owner,
        such as an Asset snapshot; their current-file integrity is insufficient.
        """
        self._ensure_ready()
        refs = tuple(refs)
        for ref in refs:
            if not isinstance(ref, AssetVersionRef):
                raise TypeError("refs must contain AssetVersionRef values")
            if ref.layer_id == "primary":
                backend = self._storage.primary
            else:
                layers = tuple(layer.backend for layer in self._storage.layers if layer.id == ref.layer_id)
                if len(layers) != 1:
                    raise AIError(ErrorCode.ASSET_VERSION_LAYER_UNKNOWN)
                backend = layers[0]
            if not isinstance(backend, _RetainedAssetBackend) or not backend.retains_versions:
                raise AIError(ErrorCode.CAPABILITY_REQUIRED_MISSING,
                              safe_details={"reason": "asset_history_not_retained", "layer_id": ref.layer_id})
        return await self.read_versions(refs)

    async def _read_version(self, backend: AssetBackend, ref: AssetVersionRef) -> bytes:
        identity = (id(backend), ref)
        flight = self._version_flights.get(identity)
        if flight is None:
            flight = _AssetVersionRead()
            self._version_flights[identity] = flight
            flight.task = asyncio.create_task(self._load_version(backend, ref, flight))

            def finished(task: asyncio.Task[bytes]) -> None:
                if self._version_flights.get(identity) is flight:
                    del self._version_flights[identity]
                if not task.cancelled():
                    task.exception()

            flight.task.add_done_callback(finished)
        task = flight.task
        assert task is not None
        flight.readers += 1
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if flight.readers == 1:
                if self._version_flights.get(identity) is flight:
                    del self._version_flights[identity]
                task.cancel()
                # The last reader owns source cleanup, including a backend
                # that delays or suppresses cancellation while releasing I/O.
                while not task.done():
                    try:
                        await asyncio.wait((task,))
                    except asyncio.CancelledError:
                        pass
                if not task.cancelled():
                    task.result()
            raise
        finally:
            flight.readers -= 1

    async def _load_version(
        self, backend: AssetBackend, ref: AssetVersionRef, flight: _AssetVersionRead
    ) -> bytes:
        identity = (id(backend), ref)
        if self._version_flights.get(identity) is flight:
            del self._version_flights[identity]
        # Only readers admitted before source I/O starts share this observation.
        # Historical existence cannot be checked without reading the version.
        value = await backend.get_at_revision(ref.key, ref.revision)
        if value is None:
            raise AIError(ErrorCode.ASSET_VERSION_NOT_FOUND)
        data = bytes(value)
        ref.verify_content(data)
        return data

    async def list_info_with_locations(
        self,
        *,
        kind: "str | None" = None,
        prefix: "str | None" = None,
        cursor: "str | None" = None,
        limit: int = 100,
    ) -> "Page[StorageLocatedInfo[AssetInfo]]":
        """Page active file metadata together with its effective storage layer."""
        self._ensure_ready()
        limit = validate_page_limit(limit)
        values = [
            located
            for located in await self._storage.list_info_with_locations()
            if located.info.status is StorageEntryStatus.NORMAL
            and (kind is None or located.info.key.kind == kind)
            and (prefix is None or located.info.key.id.startswith(prefix))
        ]
        ordered = tuple(
            sorted(values, key=lambda located: (located.info.key.kind, located.info.key.id))
        )
        revision = await self._storage.current_revision()
        start = _cursor_start(cursor, revision, kind, prefix, ordered)
        selected = ordered[start : start + limit]
        next_key = (
            _info_key(selected[-1])
            if selected and start + len(selected) < len(ordered)
            else None
        )
        return Page(selected, _make_cursor(revision, kind, prefix, next_key))

    async def snapshot(
        self,
        keys: Sequence[AssetKey],
        *,
        object_store: ObjectStore,
        expected_revision: StorageRevision | None = None,
    ) -> ObjectRef:
        """Publish a deterministic, read-only snapshot of selected assets."""
        self._ensure_ready()
        captured_revision = await self.current_revision()
        if expected_revision is not None and captured_revision != expected_revision:
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
        selected = tuple(keys)
        if len(set(selected)) != len(selected):
            raise ValueError("asset snapshot keys must be unique")
        infos = {info.key: info for info in await self.capture_metadata()}
        ordered = tuple(sorted(selected, key=lambda item: (item.kind, item.id)))
        if any(key not in infos for key in ordered):
            raise AIError(ErrorCode.STORAGE_NOT_FOUND)
        refs = await self.resolve_versions(ordered)
        if len(refs) != len(ordered):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "snapshot_resolved_version_count_mismatch"},
            )
        if any(
            not ref.matches_info(infos[key])
            for key, ref in zip(ordered, refs, strict=True)
        ):
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
        entries: list[dict[str, JsonValue]] = []
        for key, ref in zip(ordered, refs, strict=True):
            values = await self.read_versions((ref,))
            if len(values) != 1:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "asset_store", "reason": "snapshot_read_value_count_mismatch"},
                )
            value = values[0]
            info = infos[key]
            content_key = f"v{_SNAPSHOT_VERSION}/asset-content/{info.digest}"
            await _put_snapshot_object(object_store, content_key, value, digest=info.digest)
            entries.append(_snapshot_entry(info, content_key))
        if await self.current_revision() != captured_revision:
            raise AIError(ErrorCode.SNAPSHOT_CONFLICT)
        manifest: dict[str, JsonValue] = {
            "kind": "asset-snapshot",
            "format_version": _SNAPSHOT_VERSION,
            "captured_revision": captured_revision.value,
            "entries": entries,
        }
        payload = canonical_json_bytes(manifest)
        digest = hashlib.sha256(payload).hexdigest()
        key = f"v{_SNAPSHOT_VERSION}/asset-snapshot/{digest}"
        await _put_snapshot_object(object_store, key, payload, digest=digest)
        _logger.info(
            "asset snapshot published: entries=%s revision=%s digest=%s",
            len(entries),
            captured_revision.value,
            digest,
        )
        return ObjectRef(object_store.store_id, key, digest, len(payload))

    @classmethod
    def from_snapshot(
        cls,
        ref: ObjectRef,
        *,
        object_store: ObjectStore,
    ) -> "AssetStore":
        """Create a read-only AssetStore backed only by a snapshot manifest."""
        if not isinstance(ref, ObjectRef):
            raise TypeError("asset snapshot reference is invalid")
        if ref.store_id != object_store.store_id:
            raise AIError(ErrorCode.STORAGE_OWNER_MISMATCH)
        return _SnapshotAssetStore(ref, object_store)

    def _ensure_ready(self) -> None:
        if not self._ready:
            raise AIError(
                ErrorCode.RUNTIME_DEPENDENCY_NOT_READY,
                "asset store is not initialized",
            )


def _make_cursor(
    revision: StorageRevision,
    kind: "str | None",
    prefix: "str | None",
    key: "AssetKey | None",
) -> "str | None":
    if key is None:
        return None
    payload = json.dumps(
        [revision.value, kind, prefix, key.kind, key.id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


async def _single_object_chunk(value: bytes):
    if value:
        yield value


async def _put_snapshot_object(
    object_store: ObjectStore,
    key: str,
    value: bytes,
    *,
    digest: str,
) -> None:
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
        _single_object_chunk(value),
        expected_size=len(value),
        expected_digest=digest,
    )


def _snapshot_entry(info: AssetInfo, content_key: str) -> dict[str, JsonValue]:
    return {
        "key": {"kind": info.key.kind, "id": info.key.id},
        "entry_revision": info.revision.value,
        "store_revision": info.store_revision.value,
        "digest": info.digest,
        "size": info.size,
        "status": info.status.value,
        "modified_at": info.modified_at.isoformat(),
        "metadata": dict(info.metadata),
        "content": {
            "store_id": "snapshot",
            "key": content_key,
            "digest": info.digest,
            "size": info.size,
        },
    }


class _SnapshotAssetStore(AssetStore):
    def __init__(self, ref: ObjectRef, object_store: ObjectStore) -> None:
        self._ref = ref
        self._object_store = object_store
        self._entries: dict[AssetKey, AssetInfo] = {}
        self._values: dict[AssetKey, str] = {}
        self._revision: str | None = None
        self._ready = False
        self._closing = False
        self._closed = False

    @property
    def atomic_batch(self) -> bool:
        return False

    async def initialize(self) -> None:
        if self._closed or self._closing:
            raise AIError(ErrorCode.STORAGE_CLOSED)
        if self._ready:
            return
        payload = await read_object(
            self._object_store,
            self._ref.key,
            expected_digest=self._ref.digest,
            expected_size=self._ref.size,
        )
        try:
            manifest = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "snapshot_manifest_json_invalid"},
            ) from error
        if not isinstance(manifest, Mapping):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "snapshot_manifest_not_object"},
            )
        if manifest.get("kind") != "asset-snapshot":
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        format_version = manifest.get("format_version")
        if (
            isinstance(format_version, bool)
            or not isinstance(format_version, int)
            or format_version < 1
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "snapshot_manifest_version_invalid"},
            )
        if format_version != _SNAPSHOT_VERSION:
            raise AIError(ErrorCode.STORAGE_VERSION_UNSUPPORTED)
        if not isinstance(manifest.get("entries"), list):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "snapshot_manifest_entries_not_array"},
            )
        entries: dict[AssetKey, AssetInfo] = {}
        values: dict[AssetKey, str] = {}
        for raw in manifest["entries"]:
            info, content_key = _decode_snapshot_entry(raw)
            if info.key in entries:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "asset_store", "reason": "snapshot_asset_identity_duplicate"},
                )
            await read_object(
                self._object_store,
                content_key,
                expected_digest=info.digest,
                expected_size=info.size,
            )
            entries[info.key] = info
            values[info.key] = content_key
        self._entries = entries
        self._values = values
        try:
            self._revision = StorageRevision(manifest.get("captured_revision")).value
        except ValueError as error:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "asset_store", "reason": "snapshot_captured_revision_invalid"},
            ) from error
        self._ready = True

    async def close(self) -> None:
        self._ready = False
        self._closing = False
        self._closed = True

    async def current_revision(self) -> StorageRevision:
        self._ensure_ready()
        if self._revision is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "phase": "asset_store", "reason": "revision_not_loaded",
            })
        return StorageRevision(self._revision)

    async def stat(self, key: AssetKey) -> AssetInfo | None:
        self._ensure_ready()
        return self._entries.get(key)

    async def get(self, key: AssetKey) -> bytes | None:
        self._ensure_ready()
        content_key = self._values.get(key)
        if content_key is None:
            return None
        info = self._entries[key]
        return await read_object(
            self._object_store,
            content_key,
            expected_digest=info.digest,
            expected_size=info.size,
        )

    async def get_many(self, keys: Sequence[AssetKey]) -> tuple[bytes | None, ...]:
        return tuple([value async for value in _snapshot_values(self, keys)])

    async def list_info(
        self,
        *,
        kind: str | None = None,
        prefix: str | None = None,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[AssetInfo]:
        self._ensure_ready()
        limit = validate_page_limit(limit)
        values = tuple(
            info
            for info in sorted(
                self._entries.values(), key=lambda item: (item.key.kind, item.key.id)
            )
            if (kind is None or info.key.kind == kind)
            and (prefix is None or info.key.id.startswith(prefix))
        )
        start = _snapshot_cursor_start(
            cursor,
            self._ref.digest,
            kind,
            prefix,
            len(values),
        )
        selected = values[start : start + limit]
        next_cursor = (
            _snapshot_cursor(
                self._ref.digest,
                kind,
                prefix,
                start + len(selected),
            )
            if start + len(selected) < len(values)
            else None
        )
        return Page(selected, next_cursor)

    async def capture_metadata(self) -> tuple[AssetInfo, ...]:
        self._ensure_ready()
        return tuple(
            sorted(
                self._entries.values(),
                key=lambda item: (item.key.kind, item.key.id),
            )
        )

    async def local_paths(
        self,
        keys: Sequence[AssetKey],
    ) -> tuple[Path | None, ...]:
        self._ensure_ready()
        return tuple(None for _key in keys)

    async def resolve_versions(
        self,
        keys: Sequence[AssetKey],
    ) -> tuple[AssetVersionRef, ...]:
        self._ensure_ready()
        result: list[AssetVersionRef] = []
        for key in keys:
            info = self._entries.get(key)
            if info is None or info.status is not StorageEntryStatus.NORMAL:
                raise AIError(ErrorCode.STORAGE_NOT_FOUND)
            result.append(
                AssetVersionRef(
                    key,
                    "snapshot",
                    info.revision,
                    info.digest,
                    info.size,
                )
            )
        return tuple(result)

    async def read_versions(
        self,
        refs: Sequence[AssetVersionRef],
    ) -> tuple[bytes, ...]:
        self._ensure_ready()
        values: list[bytes] = []
        for ref in refs:
            if not isinstance(ref, AssetVersionRef):
                raise TypeError("refs must contain AssetVersionRef values")
            if ref.layer_id != "snapshot":
                raise AIError(ErrorCode.ASSET_VERSION_LAYER_UNKNOWN)
            info = self._entries.get(ref.key)
            if info is None or not ref.matches_info(info):
                raise AIError(ErrorCode.ASSET_VERSION_NOT_FOUND)
            value = await self.get(ref.key)
            if value is None:
                raise AIError(ErrorCode.ASSET_VERSION_NOT_FOUND)
            values.append(value)
        return tuple(values)

    async def require_retained_versions(
        self, refs: Sequence[AssetVersionRef],
    ) -> tuple[bytes, ...]:
        return await self.read_versions(refs)

    async def list_info_with_locations(
        self,
        *,
        kind: str | None = None,
        prefix: str | None = None,
        cursor: str | None = None,
        limit: int = 100,
    ) -> Page[StorageLocatedInfo[AssetInfo]]:
        page = await self.list_info(
            kind=kind,
            prefix=prefix,
            cursor=cursor,
            limit=limit,
        )
        return Page(
            tuple(StorageLocatedInfo(info, "snapshot", False) for info in page.items),
            page.next_cursor,
        )

    async def write_states(
        self,
        keys: Sequence[AssetKey],
    ) -> Mapping[AssetKey, StorageWriteState[AssetInfo]]:
        self._ensure_ready()
        return {
            key: StorageWriteState(
                None
                if (info := self._entries.get(key)) is None
                else StorageLocatedInfo(info, "snapshot", False),
                info,
                False,
            )
            for key in dict.fromkeys(keys)
        }

    async def batch_result(
        self,
        idempotency_key: str,
    ) -> "StorageBatchResult[AssetInfo, AssetKey] | None":
        del idempotency_key
        self._ensure_ready()
        raise AIError(ErrorCode.STORAGE_READ_ONLY)

    async def apply_batch(self, *args: object, **kwargs: object) -> object:
        raise AIError(ErrorCode.STORAGE_READ_ONLY)

    async def put(self, *args: object, **kwargs: object) -> object:
        raise AIError(ErrorCode.STORAGE_READ_ONLY)

    async def delete(self, *args: object, **kwargs: object) -> object:
        raise AIError(ErrorCode.STORAGE_READ_ONLY)

    async def reset(self, *args: object, **kwargs: object) -> object:
        raise AIError(ErrorCode.STORAGE_READ_ONLY)

    def _ensure_ready(self) -> None:
        if not self._ready:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, safe_details={
                "phase": "asset_store", "reason": "store_not_initialized",
            })


def _snapshot_cursor(
    snapshot_digest: str,
    kind: str | None,
    prefix: str | None,
    start: int,
) -> str:
    payload = json.dumps(
        [snapshot_digest, kind, prefix, start],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _snapshot_cursor_start(
    cursor: str | None,
    snapshot_digest: str,
    kind: str | None,
    prefix: str | None,
    size: int,
) -> int:
    if cursor is None:
        return 0
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = json.loads(
            base64.urlsafe_b64decode((cursor + padding).encode("ascii"))
        )
        if (
            not isinstance(payload, list)
            or len(payload) != 4
            or payload[0] != snapshot_digest
            or payload[1] != kind
            or payload[2] != prefix
            or isinstance(payload[3], bool)
            or not isinstance(payload[3], int)
        ):
            raise ValueError
        start = payload[3]
    except (
        ValueError,
        TypeError,
        UnicodeEncodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        binascii.Error,
    ):
        raise AIError(ErrorCode.ASSET_CURSOR_INVALID) from None
    if start < 0 or start > size:
        raise AIError(ErrorCode.ASSET_CURSOR_INVALID)
    return start


async def _snapshot_values(
    store: _SnapshotAssetStore,
    keys: Sequence[AssetKey],
):
    for key in keys:
        yield await store.get(key)


def _decode_snapshot_entry(raw: object) -> tuple[AssetInfo, str]:
    if not isinstance(raw, Mapping):
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "asset_store", "reason": "snapshot_entry_not_object"},
        )
    key_payload = raw.get("key")
    content = raw.get("content")
    try:
        if (
            not isinstance(key_payload, Mapping)
            or not isinstance(content, Mapping)
        ):
            raise ValueError
        if any(not isinstance(value, str) for value in (
            key_payload["kind"], key_payload["id"], raw["digest"],
            raw["status"], raw["modified_at"], content["key"],
        )):
            raise ValueError
        size = raw["size"]
        content_size = content["size"]
        if (
            isinstance(size, bool) or not isinstance(size, int)
            or isinstance(content_size, bool) or not isinstance(content_size, int)
        ):
            raise ValueError
        key = AssetKey(key_payload["kind"], key_payload["id"])
        digest = raw["digest"]
        info = AssetInfo(
            key=key,
            revision=StorageEntryRevision(raw["entry_revision"]),
            store_revision=StorageRevision(raw["store_revision"]),
            digest=digest,
            size=size,
            status=StorageEntryStatus(raw["status"]),
            modified_at=datetime.fromisoformat(raw["modified_at"]),
            metadata=raw.get("metadata", {}),
        )
        if (
            content.get("store_id") != "snapshot"
            or content.get("digest") != info.digest
            or content.get("size") != info.size
        ):
            raise ValueError
        return info, content["key"]
    except (KeyError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "asset_store", "reason": "snapshot_entry_fields_invalid"},
        ) from error


def _batch_request_digest(
    changes: Sequence[StorageChange[AssetKey, bytes]],
    expected_revision: StorageRevision | None,
) -> str:
    return canonical_sha256(
        {
            "expected_revision": (
                None if expected_revision is None else expected_revision.value
            ),
            "changes": [
                {
                    "operation": change.operation.value,
                    "kind": change.key.kind,
                    "id": change.key.id,
                    "value_digest": (
                        None
                        if change.value is None
                        else hashlib.sha256(bytes(change.value)).hexdigest()
                    ),
                    "value_size": None if change.value is None else len(change.value),
                    "expected_revision": (
                        None
                        if change.expected_revision is None
                        else change.expected_revision.value
                    ),
                    "metadata": dict(change.metadata),
                }
                for change in changes
            ],
        }
    )


def _cursor_start(
    cursor: "str | None",
    revision: StorageRevision,
    kind: "str | None",
    prefix: "str | None",
    values: "Sequence[AssetInfo | StorageLocatedInfo[AssetInfo]]",
) -> int:
    if cursor is None:
        return 0
    try:
        padding = "=" * (-len(cursor) % 4)
        payload = json.loads(
            base64.urlsafe_b64decode((cursor + padding).encode("ascii"))
        )
        if (
            not isinstance(payload, list)
            or len(payload) != 5
            or payload[0] != revision.value
            or payload[1] != kind
            or payload[2] != prefix
            or not isinstance(payload[3], str)
            or not isinstance(payload[4], str)
        ):
            raise ValueError
        last = payload[3], payload[4]
    except (
        ValueError,
        TypeError,
        UnicodeEncodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        binascii.Error,
    ):
        raise AIError(ErrorCode.ASSET_CURSOR_INVALID) from None
    return next(
        (
            index
            for index, value in enumerate(values)
            if (_info_key(value).kind, _info_key(value).id) > last
        ),
        len(values),
    )


def _info_key(value: "AssetInfo | StorageLocatedInfo[AssetInfo]") -> AssetKey:
    return value.info.key if isinstance(value, StorageLocatedInfo) else value.key


__all__ = ["AssetContentCache", "AssetStore", "AssetStoreReader", "RetainedAssetReader"]
