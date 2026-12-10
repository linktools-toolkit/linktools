#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the SQLite CacheStore now used by Environment.cache."""
import sqlite3
import threading

import pytest

from linktools.core import CacheStore, JsonCodec, BytesCodec
from linktools.errors import (
    CacheValueError, CacheCodecError, CacheBusyError,
)
from linktools.types import MISSING


@pytest.fixture
def store(tmp_path):
    s = CacheStore(tmp_path / "cache.db")
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def ns(store):
    return store.namespace("test")


# --------------------------------------------------------------------------- #
# value semantics -- falsy values round-trip; existence by row presence.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value", [None, False, True, 0, 0.0, "", "x", [1], {"a": 1}])
def test_falsy_roundtrip(ns, value):
    ns.set("k", value)
    assert ns.contains("k") is True
    assert ns.get("k") == value


def test_missing_key_returns_default(ns):
    assert ns.get("nope") is None
    assert ns.get("nope", default="sentinel") == "sentinel"
    assert ns.get("nope", default=MISSING) is MISSING
    assert ns.contains("nope") is False


def test_stored_none_is_distinguishable_from_missing(ns):
    ns.set("k", None)
    assert ns.contains("k") is True
    assert ns.get("k", default="sentinel") is None  # stored None, not the default


def test_contains_does_not_read_payload_column(store):
    ns = store.namespace("binary", codec=BytesCodec())
    ns.set("present", b"cached bytes")
    conn = store._conn()

    def authorizer(action, table, column, _database, _trigger):
        if action == sqlite3.SQLITE_READ and table == "cache_entries" and column == "value":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorizer)
    try:
        assert ns.contains("present")
        assert not ns.contains("absent")
    finally:
        conn.set_authorizer(lambda *_args: sqlite3.SQLITE_OK)
    assert ns.get("present") == b"cached bytes"


# --------------------------------------------------------------------------- #
# TTL
# --------------------------------------------------------------------------- #

def test_ttl_none_never_expires(ns):
    ns.set("k", "v", ttl=None)
    assert ns.get("k") == "v"


def test_ttl_zero_is_immediately_expired(ns):
    ns.set("k", "v", ttl=0)
    assert ns.contains("k") is False
    assert ns.get("k", default="gone") == "gone"


def test_ttl_negative_is_rejected(ns):
    with pytest.raises(CacheValueError):
        ns.set("k", "v", ttl=-1)


def test_ttl_expires_after_time(ns, monkeypatch):
    # The store uses time.time() (UTC unix) for persistent TTL.
    import linktools.core._cache as mod
    clock = [1000.0]
    monkeypatch.setattr(mod.time, "time", lambda: clock[0])
    ns.set("k", "v", ttl=10)         # expires at 1010
    assert ns.get("k") == "v"
    clock[0] = 1011.0
    assert ns.contains("k") is False  # expired -> lazily removed
    assert ns.get("k", default="gone") == "gone"


# --------------------------------------------------------------------------- #
# atomic increment
# --------------------------------------------------------------------------- #

def test_incr_missing_uses_initial_plus_delta(ns):
    assert ns.increment("c", delta=5, initial=0) == 5
    assert ns.get("c") == 5


def test_incr_existing_adds_delta(ns):
    ns.set("c", 7)
    assert ns.increment("c", delta=5) == 12
    assert ns.get("c") == 12


@pytest.mark.manual
def test_incr_concurrent_same_key_is_lossless(store):
    ns = store.namespace("counters")
    ns.set("c", 0)
    barrier = threading.Event()

    def worker():
        barrier.wait()
        for _ in range(50):
            ns.increment("c", delta=1, initial=0)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    barrier.set()
    for t in threads:
        t.join()
    # 8 threads * 50 increments, no lost updates.
    assert ns.get("c") == 400


def test_increment_shares_a_store_across_threads(store):
    ns = store.namespace("threaded-counters")
    ns.set("c", 0)
    start = threading.Event()
    results, errors = [], []

    def worker():
        start.wait()
        try:
            results.append(ns.increment("c"))
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    start.set()
    for thread in threads:
        thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in threads)
    if errors:
        raise errors[0]
    assert sorted(results) == [1, 2]
    assert ns.get("c") == 2


def test_increment_serializes_competing_read_modify_write(store, monkeypatch):
    ns = store.namespace("counters")
    ns.set("c", 0)
    competing = CacheStore(store.path)
    competing._conn().execute("PRAGMA busy_timeout=0")
    other = competing.namespace("counters")
    decode = store.codec.decode
    observed = []

    def interleave(blob):
        value = decode(blob)
        if not observed:
            observed.append(value)
            # Attempt the other connection's update after this increment has
            # read its value, but before it can write the replacement.
            with pytest.raises(CacheBusyError):
                other.increment("c")
        return value

    monkeypatch.setattr(store.codec, "decode", interleave)
    try:
        assert ns.increment("c") == 1
        assert observed == [0]
        assert other.increment("c") == 2
        assert ns.get("c") == 2
    finally:
        competing.close()


# --------------------------------------------------------------------------- #
# transactions
# --------------------------------------------------------------------------- #

def test_transaction_commits_atomically(ns):
    with ns.transaction() as tx:
        tx.set("a", 1)
        tx.set("b", 2)
    assert ns.get("a") == 1 and ns.get("b") == 2


def test_transaction_rolls_back_on_error(ns):
    ns.set("keep", "yes")
    with pytest.raises(RuntimeError):
        with ns.transaction() as tx:
            tx.set("a", 1)
            raise RuntimeError("boom")
    assert ns.get("a", default="nope") == "nope"
    assert ns.get("keep") == "yes"  # pre-existing data untouched


def test_increment_inside_transaction(ns):
    # increment() must compose with an outer transaction (uses _exec_in_tx,
    # not a nested _begin) -- two increments in one tx accumulate to 2.
    with ns.transaction():
        assert ns.increment("n") == 1
        assert ns.increment("n") == 2
    assert ns.get("n") == 2


# --------------------------------------------------------------------------- #
# iteration + namespaces
# --------------------------------------------------------------------------- #

def test_keys_and_items_are_snapshots(ns):
    ns.set("a", 1)
    ns.set("b", 2)
    assert sorted(ns.keys()) == ["a", "b"]
    assert dict(ns.items()) == {"a": 1, "b": 2}


def test_namespaces_are_isolated(store):
    a = store.namespace("a")
    b = store.namespace("b")
    a.set("k", 1)
    b.set("k", 2)
    assert a.get("k") == 1
    assert b.get("k") == 2


# --------------------------------------------------------------------------- #
# codecs
# --------------------------------------------------------------------------- #

def test_bytes_codec(store):
    ns = store.namespace("raw", codec=BytesCodec())
    ns.set("k", b"\x00\x01")
    assert ns.get("k") == b"\x00\x01"


def test_bytes_codec_rejects_non_bytes(store):
    ns = store.namespace("raw", codec=BytesCodec())
    with pytest.raises(CacheCodecError):
        ns.set("k", "not bytes")


def test_corrupt_blob_raises_codec_error(store):
    ns = store.namespace("bad")
    ns.set("k", {"x": 1})
    # Corrupt the stored blob directly.
    store._conn().execute(
        "UPDATE cache_entries SET value=? WHERE namespace='bad' AND key='k'",
        (b"not-json",))
    with pytest.raises(CacheCodecError):
        ns.get("k")


# --------------------------------------------------------------------------- #
# delete
# --------------------------------------------------------------------------- #

def test_delete_returns_bool(ns):
    ns.set("k", 1)
    assert ns.delete("k") is True
    assert ns.delete("k") is False  # already gone
    assert ns.contains("k") is False
