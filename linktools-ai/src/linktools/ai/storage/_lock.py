#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Process and shared-filesystem coordination primitives."""

import asyncio
import hashlib
import json
import os
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

from filelock import FileLock, Timeout
from linktools.core import environ

from ..errors import AIError, ErrorCode
from ._files import write_bytes_atomic

_logger = environ.get_logger("ai.storage.lock")
_DETACHED_LOCK_TASKS: set[asyncio.Task[object]] = set()


class KeyedAsyncLock:
    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._owners: dict[str, asyncio.Task[object]] = {}
        self._references: dict[str, int] = {}
        self._guard = asyncio.Lock()

    async def acquire(self, key: str, *, timeout: "float | None" = None) -> None:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("keyed lock requires an asyncio task")
        owner = cast("asyncio.Task[object]", task)
        async with self._guard:
            if self._owners.get(key) is task:
                raise RuntimeError(f"recursive keyed lock acquisition: {key}")
            lock = self._locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[key] = lock
            self._references[key] = self._references.get(key, 0) + 1
        acquired = False
        try:
            if timeout is None:
                await lock.acquire()
            else:
                await asyncio.wait_for(lock.acquire(), timeout=timeout)
            acquired = True
            async with self._guard:
                self._owners[key] = owner
        except BaseException:
            if acquired:
                lock.release()
            async with self._guard:
                self._drop_reference(key)
            raise

    async def release(self, key: str) -> None:
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("keyed lock release requires an asyncio task")
        await self._release_owned(key, cast("asyncio.Task[object]", task))

    async def _release_owned(
        self,
        key: str,
        owner: "asyncio.Task[object]",
    ) -> None:
        async with self._guard:
            lock = self._locks.get(key)
            if lock is None or not lock.locked():
                return
            if self._owners.get(key) is not owner:
                raise RuntimeError(f"keyed lock owner mismatch: {key}")
            self._owners.pop(key, None)
            lock.release()
            self._drop_reference(key)

    def _drop_reference(self, key: str) -> None:
        references = self._references[key] - 1
        if references:
            self._references[key] = references
        else:
            del self._references[key]
            del self._locks[key]


@dataclass(frozen=True, slots=True)
class Lease:
    key: str
    fence: int
    token: str


class ProcessLeaseCoordinator:
    def __init__(self) -> None:
        self._locks = KeyedAsyncLock()
        self._fences: dict[str, int] = {}
        self._active: dict[str, Lease] = {}
        self._lock_owners: dict[str, asyncio.Task[object]] = {}

    async def acquire(self, key: str) -> Lease:
        if not key:
            raise ValueError("lease key must not be empty")
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("process lease requires an asyncio task")
        owner = cast("asyncio.Task[object]", owner)
        await self._locks.acquire(key)
        fence = self._fences.get(key, 0) + 1
        lease = Lease(key, fence, uuid4().hex)
        self._fences[key] = fence
        self._active[key] = lease
        self._lock_owners[key] = owner
        return lease

    async def renew(self, lease: Lease) -> Lease:
        return lease

    async def release(self, lease: Lease) -> None:
        active = self._active.get(lease.key)
        if active != lease:
            return
        owner = self._lock_owners.pop(lease.key, None)
        if owner is None:
            raise RuntimeError(f"process lease owner missing: {lease.key}")
        self._active.pop(lease.key, None)
        await self._locks._release_owned(lease.key, owner)


class FilesystemLeaseCoordinator:
    """Coordinate one key across processes sharing a filesystem root."""

    def __init__(self, root: "str | Path", *, lease_seconds: float = 30.0) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self.root = Path(root).expanduser().resolve()
        self.lease_seconds = lease_seconds
        self._locks = KeyedAsyncLock()
        self._active: dict[str, Lease] = {}
        self._lock_owners: dict[str, asyncio.Task[object]] = {}

    async def acquire(self, key: str, *, timeout: float = 30.0) -> Lease:
        if not key:
            raise ValueError("lease key must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("filesystem lease requires an asyncio task")
        owner = cast("asyncio.Task[object]", owner)
        deadline = time.monotonic() + timeout
        lock_acquired = False
        attempt_cleanup_detached = False
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out acquiring lease: {key}")
            try:
                await self._locks.acquire(key, timeout=remaining)
            except asyncio.TimeoutError as error:
                raise TimeoutError(f"timed out acquiring lease: {key}") from error
            lock_acquired = True
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out acquiring lease: {key}")
                attempt_task = asyncio.create_task(
                    asyncio.to_thread(self._try_acquire, key, deadline)
                )
                try:
                    lease = await asyncio.wait_for(
                        asyncio.shield(attempt_task),
                        timeout=remaining,
                    )
                except (asyncio.CancelledError, asyncio.TimeoutError) as error:
                    attempt_cleanup_detached = True
                    _detach_lock_task(
                        asyncio.create_task(
                            self._finish_abandoned_attempt(
                                attempt_task,
                                key,
                                owner,
                            )
                        ),
                        "filesystem lease acquire cleanup",
                    )
                    if isinstance(error, asyncio.TimeoutError):
                        raise TimeoutError(f"timed out acquiring lease: {key}") from error
                    raise
                if lease is not None:
                    self._active[key] = lease
                    self._lock_owners[key] = owner
                    _logger.debug(
                        "file lease acquired: key=%s fence=%s",
                        key,
                        lease.fence,
                    )
                    return lease
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out acquiring lease: {key}")
                await asyncio.sleep(min(0.01, remaining))
        except BaseException:
            if not attempt_cleanup_detached and lock_acquired:
                await self._locks._release_owned(key, owner)
            raise

    async def _finish_abandoned_attempt(
        self,
        attempt_task: "asyncio.Task[Lease | None]",
        key: str,
        owner: "asyncio.Task[object]",
    ) -> None:
        lease: Lease | None = None
        try:
            lease = await attempt_task
        except asyncio.CancelledError:
            pass
        except BaseException:  # noqa: BLE001
            _logger.exception(
                "filesystem lease acquisition failed: key=%s",
                key,
            )
        if lease is not None:
            try:
                await asyncio.to_thread(self._release, lease)
            except BaseException:  # noqa: BLE001
                _logger.exception(
                    "filesystem lease acquire cleanup failed: key=%s",
                    key,
                )
        await self._locks._release_owned(key, owner)

    async def renew(self, lease: Lease) -> Lease:
        if self._active.get(lease.key) != lease:
            return lease
        renewed = await asyncio.to_thread(self._renew, lease)
        if renewed or self._active.get(lease.key) != lease:
            return lease
        owner = self._lock_owners.get(lease.key)
        if owner is None:
            raise RuntimeError(f"filesystem lease owner missing: {lease.key}")
        await self._locks._release_owned(lease.key, owner)
        self._active.pop(lease.key, None)
        self._lock_owners.pop(lease.key, None)
        return lease

    async def _finish_cancelled_release(
        self,
        release_task: "asyncio.Task[None]",
        key: str,
        owner: "asyncio.Task[object]",
    ) -> None:
        try:
            await release_task
        except asyncio.CancelledError:
            pass
        except BaseException:  # noqa: BLE001
            _logger.exception(
                "filesystem lease release failed during cancellation cleanup: key=%s",
                key,
            )
        await self._locks._release_owned(key, owner)

    async def release(self, lease: Lease) -> None:
        if self._active.get(lease.key) != lease:
            return
        owner = self._lock_owners.pop(lease.key, None)
        if owner is None:
            raise RuntimeError(f"filesystem lease owner missing: {lease.key}")
        self._active.pop(lease.key, None)
        release_task = asyncio.create_task(asyncio.to_thread(self._release, lease))
        try:
            await asyncio.shield(release_task)
        except asyncio.CancelledError:
            _detach_lock_task(
                asyncio.create_task(
                    self._finish_cancelled_release(release_task, lease.key, owner)
                ),
                "filesystem lease release cleanup",
            )
            raise
        except BaseException as error:  # noqa: BLE001
            await self._locks._release_owned(lease.key, owner)
            raise error
        await self._locks._release_owned(lease.key, owner)

    def _try_acquire(self, key: str, deadline: float) -> "Lease | None":
        if time.monotonic() >= deadline:
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        name = _lease_name(key)
        lease_path = self.root / f"{name}.lease"
        try:
            with _lease_guard(
                self.root,
                key,
                timeout=max(0.0, deadline - time.monotonic()),
            ):
                if time.monotonic() >= deadline:
                    return None
                now = time.time()
                try:
                    current = _read_record(lease_path)
                except FileNotFoundError:
                    current = None
                if current is not None and float(current.get("expires_at", 0)) > now:
                    return None
                if current is not None:
                    lease_path.unlink(missing_ok=True)
                fence = _next_fence(
                    self.root / f"{name}.fence",
                    timeout=max(0.0, deadline - time.monotonic()),
                )
                if time.monotonic() >= deadline:
                    return None
                token = uuid4().hex
                record = {
                    "key": key,
                    "fence": fence,
                    "token": token,
                    "expires_at": time.time() + self.lease_seconds,
                }
                descriptor: int | None = None
                try:
                    descriptor = os.open(
                        lease_path,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                    )
                    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                        descriptor = None
                        json.dump(
                            record,
                            handle,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        handle.flush()
                        os.fsync(handle.fileno())
                except BaseException:
                    if descriptor is not None:
                        os.close(descriptor)
                    lease_path.unlink(missing_ok=True)
                    raise
                return Lease(key, fence, token)
        except Timeout:
            return None

    def _renew(self, lease: Lease) -> bool:
        path = self.root / f"{_lease_name(lease.key)}.lease"
        with _lease_guard(self.root, lease.key):
            try:
                record = _read_record(path)
            except FileNotFoundError:
                return False
            if (
                record.get("token") != lease.token
                or int(record.get("fence", -1)) != lease.fence
            ):
                return False
            record["expires_at"] = time.time() + self.lease_seconds
            _write_record(path, record)
            return True

    def _release(self, lease: Lease) -> None:
        path = self.root / f"{_lease_name(lease.key)}.lease"
        with _lease_guard(self.root, lease.key):
            try:
                record = _read_record(path)
            except FileNotFoundError:
                return
            if (
                record.get("token") == lease.token
                and int(record.get("fence", -1)) == lease.fence
            ):
                path.unlink(missing_ok=True)


def _lease_name(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@contextmanager
def _lease_guard(
    root: Path,
    key: str,
    *,
    timeout: float | None = None,
) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    guard_path = root / f"{_lease_name(key)}.guard"
    lock = FileLock(str(guard_path), thread_local=False)
    lock.acquire(timeout=-1 if timeout is None else timeout)
    try:
        yield
    finally:
        lock.release()


class FilesystemWriterLock:
    """Hold a non-blocking advisory lock for a runtime lifetime."""

    def __init__(self, path: "str | Path") -> None:
        self.path = Path(path)
        self._lock: FileLock | None = None
        self._release_task: asyncio.Task[None] | None = None

    @property
    def acquired(self) -> bool:
        return self._lock is not None

    async def acquire(self) -> None:
        if self._lock is not None:
            return
        if self._release_task is not None and not self._release_task.done():
            raise AIError(
                ErrorCode.STORAGE_CONFLICT,
                safe_details={"phase": "writer_lock", "reason": "previous_lock_release_pending"},
            )
        lock = FileLock(str(self.path), thread_local=False)
        acquire_task = asyncio.create_task(asyncio.to_thread(self._acquire, lock))
        try:
            acquired = await asyncio.shield(acquire_task)
        except asyncio.CancelledError:
            _detach_lock_task(
                asyncio.create_task(
                    _finish_cancelled_writer_acquire(acquire_task, lock)
                ),
                "writer lock acquire cleanup",
            )
            raise
        except Timeout as error:
            raise AIError(
                ErrorCode.STORAGE_CONFLICT,
                safe_details={"phase": "writer_lock", "reason": "writer_lock_busy"},
            ) from error
        if not acquired:
            raise AIError(
                ErrorCode.STORAGE_CONFLICT,
                safe_details={"phase": "writer_lock", "reason": "writer_lock_busy"},
            )
        self._lock = lock
        _logger.debug("runtime writer lock acquired: path=%s", self.path)

    async def release(self) -> None:
        task = self._release_task
        if task is None:
            lock = self._lock
            if lock is None:
                return
            task = asyncio.create_task(asyncio.to_thread(lock.release))
            self._release_task = task
            task.add_done_callback(
                lambda done, selected=lock: self._release_done(done, selected)
            )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        _logger.debug("runtime writer lock released: path=%s", self.path)

    def _release_done(
        self,
        task: "asyncio.Task[None]",
        lock: FileLock,
    ) -> None:
        succeeded = False
        try:
            task.result()
            succeeded = True
        except asyncio.CancelledError:
            pass
        except BaseException:  # noqa: BLE001
            _logger.exception("runtime writer lock release failed: path=%s", self.path)
        finally:
            if succeeded and self._lock is lock:
                self._lock = None
            if self._release_task is task:
                self._release_task = None

    def _acquire(self, lock: FileLock) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock.acquire(timeout=0)
        return True


_filesystem_mutation_locks = KeyedAsyncLock()


class FilesystemMutationLock:
    """Acquire a short-lived process and filesystem mutation lock."""

    def __init__(self, path: "str | Path", *, poll_interval: float = 0.01) -> None:
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.path = Path(path).expanduser().resolve(strict=False)
        self.poll_interval = poll_interval
        self._lock = FileLock(str(self.path), thread_local=False)
        self._acquired = False
        self._key = str(self.path)
        self._owner_task: asyncio.Task[object] | None = None

    @property
    def acquired(self) -> bool:
        return self._acquired

    async def __aenter__(self) -> "FilesystemMutationLock":  # noqa: PYI034
        try:
            await asyncio.to_thread(
                self.path.parent.mkdir,
                parents=True,
                exist_ok=True,
            )
        except OSError as error:
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE,
                safe_details={"phase": "mutation_lock", "reason": "lock_directory_create_failed", "errno": error.errno},
            ) from error
        await _filesystem_mutation_locks.acquire(self._key)
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("filesystem mutation lock requires an asyncio task")
        self._owner_task = cast("asyncio.Task[object]", owner)
        cleanup_detached = False
        try:
            while True:
                acquire_task = asyncio.create_task(asyncio.to_thread(self._try_acquire))
                try:
                    acquired = await asyncio.shield(acquire_task)
                except asyncio.CancelledError:
                    cleanup_detached = True
                    _detach_lock_task(
                        asyncio.create_task(
                            self._finish_cancelled_acquire(acquire_task)
                        ),
                        "filesystem mutation acquire cleanup",
                    )
                    raise
                if acquired:
                    break
                await asyncio.sleep(self.poll_interval)
        except OSError as error:
            await self._release_process_lock()
            raise AIError(
                ErrorCode.STORAGE_UNAVAILABLE,
                safe_details={"phase": "mutation_lock", "reason": "lock_file_acquire_failed", "errno": error.errno},
            ) from error
        except asyncio.CancelledError:
            if not cleanup_detached:
                _detach_lock_task(
                    asyncio.create_task(self._release_process_lock()),
                    "filesystem mutation process lock cleanup",
                )
            raise
        except BaseException:
            if self._acquired:
                await asyncio.to_thread(self._release)
                self._acquired = False
            await self._release_process_lock()
            raise
        _logger.debug("filesystem mutation lock acquired: path=%s", self.path)
        return self

    async def _finish_cancelled_acquire(
        self,
        acquire_task: "asyncio.Task[bool]",
    ) -> None:
        acquired = False
        try:
            acquired = await acquire_task
        except BaseException:  # noqa: BLE001
            _logger.exception(
                "filesystem mutation acquire cleanup failed: path=%s",
                self.path,
            )
        if acquired or self._acquired:
            try:
                await asyncio.to_thread(self._release)
                self._acquired = False
            except BaseException:  # noqa: BLE001
                _logger.exception(
                    "filesystem mutation late lock release failed: path=%s",
                    self.path,
                )
                return
        await self._release_process_lock()

    @asynccontextmanager
    async def local(self) -> AsyncIterator[None]:
        await _filesystem_mutation_locks.acquire(self._key)
        try:
            yield
        finally:
            await _filesystem_mutation_locks.release(self._key)

    async def __aexit__(
        self,
        exc_type: object,
        exc: object,
        traceback: object,
    ) -> None:
        if not self._acquired:
            return
        release_task = asyncio.create_task(asyncio.to_thread(self._release))
        try:
            await asyncio.shield(release_task)
        except asyncio.CancelledError:
            _detach_lock_task(
                asyncio.create_task(
                    self._finish_cancelled_release(release_task)
                ),
                "filesystem mutation release cleanup",
            )
            raise
        self._acquired = False
        await self._release_process_lock()
        _logger.debug("filesystem mutation lock released: path=%s", self.path)

    async def _finish_cancelled_release(
        self,
        release_task: "asyncio.Task[None]",
    ) -> None:
        try:
            await release_task
        except BaseException:  # noqa: BLE001
            _logger.exception(
                "filesystem mutation lock release failed: path=%s",
                self.path,
            )
            return
        self._acquired = False
        await self._release_process_lock()
        _logger.debug("filesystem mutation lock released: path=%s", self.path)

    async def _release_process_lock(self) -> None:
        owner = self._owner_task
        if owner is None:
            return
        await _filesystem_mutation_locks._release_owned(self._key, owner)
        self._owner_task = None

    def _try_acquire(self) -> bool:
        try:
            self._lock.acquire(timeout=0)
        except Timeout:
            return False
        self._acquired = True
        return True

    def _release(self) -> None:
        self._lock.release()


def _read_record(path: Path) -> "dict[str, str | int | float]":
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("invalid lease record")  # noqa: TRY004
    return value


def _read_fence(path: Path) -> int:
    try:
        value = int(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0
    if value < 0:
        raise ValueError("invalid lease fence")
    return value


def _next_fence(path: Path, *, timeout: float | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(path) + ".lock", thread_local=False)
    lock.acquire(timeout=-1 if timeout is None else timeout)
    try:
        fence = _read_fence(path) + 1
        write_bytes_atomic(path, str(fence).encode("utf-8"), fsync=True)
        return fence
    finally:
        lock.release()


def _write_record(
    path: Path,
    record: "dict[str, str | int | float]",
) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)


async def _finish_cancelled_writer_acquire(
    acquire_task: "asyncio.Task[bool]",
    lock: FileLock,
) -> None:
    try:
        acquired = await acquire_task
    except BaseException:  # noqa: BLE001
        return
    if not acquired:
        return
    try:
        await asyncio.to_thread(lock.release)
    except BaseException:  # noqa: BLE001
        _logger.exception("cancelled writer acquire cleanup failed")


def _detach_lock_task(task: "asyncio.Task[object]", label: str) -> None:
    _DETACHED_LOCK_TASKS.add(task)

    def consume(done: "asyncio.Task[object]") -> None:
        try:
            done.result()
        except asyncio.CancelledError:
            pass
        except BaseException:  # noqa: BLE001
            _logger.exception("detached %s failed", label)
        finally:
            _DETACHED_LOCK_TASKS.discard(done)

    task.add_done_callback(consume)


__all__ = [
    "FilesystemLeaseCoordinator",
    "FilesystemMutationLock",
    "FilesystemWriterLock",
    "KeyedAsyncLock",
    "Lease",
    "ProcessLeaseCoordinator",
]
