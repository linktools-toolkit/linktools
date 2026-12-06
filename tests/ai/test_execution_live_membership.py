#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model metadata uses the live tree's authorized discovery without a duplicate scan."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace

import pytest

from linktools.ai.core import Principal
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ExecutionDiscovered, ExecutionStreamEvent, ExecutionTreeEvent, ExecutionView, TaskModelProjection
from linktools.ai.execution import tree as tree_module

from .test_execution_root_observation import _History, _handle


class _ScopedHistory(_History):
    async def read_model_interaction_metadata(self, execution_id, **kwargs):
        rows = await super().read_model_interaction_metadata(execution_id, **kwargs)
        return tuple(replace(row, execution_id=execution_id) for row in rows)


@pytest.mark.asyncio
async def test_model_watch_discovery_finds_a_child_before_any_child_event(monkeypatch):
    handle, reader, events, broker, active = _handle()
    history = _ScopedHistory()
    present = False
    authority_reads = []
    captures = 0
    closed = asyncio.Event()

    async def children(execution_id, *, principal):
        authority_reads.append(execution_id)
        return (reader.child,) if execution_id == "execution" and present else ()

    async def parked(execution_id, **kwargs):
        await closed.wait()
        if False:
            yield

    async def capture(*args, **kwargs):
        nonlocal captures
        captures += 1
        return await original_capture(*args, **kwargs)

    original_capture = handle._binding.capture_tree
    reader.list_children = children
    events.stream = parked
    handle = replace(handle, _binding=replace(
        handle._binding, history=history, capture_tree=capture,
    ))
    monkeypatch.setattr(tree_module, "_DISCOVERY_BACKOFF_INITIAL", 0.01)
    watch = handle.watch(include_model_interactions=True)
    try:
        first = await asyncio.wait_for(anext(watch), 1)
        assert isinstance(first.event, TaskModelProjection) and first.event.item.execution_id == "execution"
        present = True
        child = await asyncio.wait_for(anext(watch), 1)
        assert isinstance(child.event, TaskModelProjection) and child.event.item.execution_id == "child"
        assert child.event.item.depth == 1
        assert "child" in authority_reads
        assert authority_reads.count("execution") == 2
        assert captures == 0
    finally:
        await watch.aclose()
    assert not active and not broker._subscriptions
    assert all(subscription.closed for subscription in history.subscriptions)


@pytest.mark.asyncio
@pytest.mark.parametrize("regression", ["event_watermark", "deleted_child"])
async def test_composed_idle_sample_enforces_latest_delivered_cursor(monkeypatch, regression):
    handle, reader, events, broker, active = _handle()
    tick = asyncio.Event()
    deleted = False

    async def parked(execution_id, **kwargs):
        if execution_id == "child":
            yield ExecutionStreamEvent("child", 1, "MODEL_REQUEST_STARTED", {})
        await asyncio.Event().wait()

    async def inspect(execution_id, **kwargs):
        if deleted and execution_id == "child":
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        return await original_inspect(execution_id, **kwargs)

    async def children(execution_id, **kwargs):
        if deleted:
            return ()
        return await original_list_children(execution_id, **kwargs)

    async def sleep(delay):
        assert delay == 1.0
        await tick.wait()

    original_inspect = reader.inspect
    original_list_children = reader.list_children
    reader.inspect = inspect
    reader.list_children = children
    events.stream = parked
    history = _ScopedHistory()
    handle = replace(handle, _binding=replace(handle._binding, history=history))
    monkeypatch.setattr(tree_module, "asyncio", SimpleNamespace(**(vars(asyncio) | {"sleep": sleep})))
    watch = handle.watch(include_model_interactions=True)
    try:
        while True:
            item = await asyncio.wait_for(anext(watch), 1)
            if isinstance(item.event, ExecutionTreeEvent):
                assert item.event.execution_id == "child" and item.event.event.durable_seq == 1
                break
        if regression == "event_watermark":
            reader.child = replace(reader.child, event_seq=0)
            error = ErrorCode.STORAGE_INTEGRITY_ERROR
        else:
            deleted = True
            error = ErrorCode.AUTHORIZATION_DENIED
        tick.set()
        with pytest.raises(AIError) as caught:
            await asyncio.wait_for(anext(watch), 1)
        assert caught.value.code is error
    finally:
        await watch.aclose()
    assert not active and not broker._subscriptions


@pytest.mark.asyncio
async def test_capture_checks_cursors_at_read_start_not_after_a_concurrent_event(monkeypatch):
    handle, reader, events, broker, active = _handle()
    history = _ScopedHistory()
    entered = asyncio.Event()
    capture_release = asyncio.Event()
    event_release = asyncio.Event()
    tick = asyncio.Event()
    reader.root = replace(reader.root, event_seq=0)
    root_inspects = 0

    async def parked(execution_id, **kwargs):
        if execution_id == "execution":
            await event_release.wait()
            yield ExecutionStreamEvent(execution_id, 1, "MODEL_REQUEST_STARTED", {})
        await asyncio.Event().wait()

    async def inspect(execution_id, **kwargs):
        nonlocal root_inspects
        view = await original_inspect(execution_id, **kwargs)
        if execution_id == "execution":
            root_inspects += 1
            if root_inspects == 2:
                entered.set()
                await capture_release.wait()
        return view

    async def sleep(delay):
        await tick.wait()
        tick.clear()

    original_inspect = reader.inspect
    reader.inspect = inspect
    events.stream = parked
    handle = replace(handle, _binding=replace(handle._binding, history=history))
    monkeypatch.setattr(tree_module, "asyncio", SimpleNamespace(**(vars(asyncio) | {"sleep": sleep})))
    watch = handle.watch(include_descendants=True, include_model_interactions=True)
    try:
        assert isinstance((await asyncio.wait_for(anext(watch), 1)).event, TaskModelProjection)
        assert isinstance((await asyncio.wait_for(anext(watch), 1)).event, TaskModelProjection)
        pending = asyncio.create_task(anext(watch))
        tick.set()
        await asyncio.wait_for(entered.wait(), 1)
        event_release.set()
        event = (await asyncio.wait_for(pending, 1)).event
        assert isinstance(event, ExecutionTreeEvent) and event.event.durable_seq == 1
        reader.root = replace(reader.root, event_seq=1)
        history.rows.append(replace(history.rows[0], model_request_seq=2))
        capture_release.set()
        projected = (await asyncio.wait_for(anext(watch), 1)).event
        assert isinstance(projected, TaskModelProjection) and projected.item.model_request_seq == 2
    finally:
        await watch.aclose()
    assert not active and not broker._subscriptions


@pytest.mark.asyncio
@pytest.mark.parametrize("discovery", ["broker", "durable_index"])
@pytest.mark.parametrize("topology", [False, True])
async def test_child_admitted_after_capture_keeps_its_first_event(
    monkeypatch: pytest.MonkeyPatch, discovery: str, topology: bool,
) -> None:
    handle, reader, events, broker, active = _handle()
    reader.root = replace(reader.root, event_seq=0)
    reader.child = replace(reader.child, event_seq=0)
    admitted = False
    root_opened = asyncio.Event()
    child_opened = asyncio.Event()
    first_child_event = asyncio.Event()

    async def children(execution_id: str, *, principal: Principal) -> tuple[ExecutionView, ...]:
        return (reader.child,) if execution_id == "execution" and admitted else ()

    async def parked(
        execution_id: str, *, principal: Principal, after_event_seq: int = 0,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        await reader.inspect(execution_id, principal=principal)
        if execution_id == "execution":
            root_opened.set()
        else:
            child_opened.set()
            await first_child_event.wait()
            if after_event_seq < 1:
                yield ExecutionStreamEvent(execution_id, 1, "MODEL_REQUEST_STARTED", {})
        await asyncio.Event().wait()

    reader.list_children = children
    events.stream = parked
    monkeypatch.setattr(tree_module, "_DISCOVERY_BACKOFF_INITIAL", 0.01 if discovery == "durable_index" else 30)
    captured = await handle.capture_progress()
    assert [node.execution_id for node in captured.nodes] == ["execution"]
    watch = handle.watch_progress(cursor=captured.cursor) if topology else handle.watch(cursor=captured.cursor)
    pending = asyncio.create_task(anext(watch))
    try:
        await asyncio.wait_for(root_opened.wait(), 1)
        admitted = True
        if discovery == "broker":
            broker.publish("execution", "child")
        await asyncio.wait_for(child_opened.wait(), 1)
        if topology:
            notice = await asyncio.wait_for(pending, 1)
            assert isinstance(notice, ExecutionDiscovered)
            assert (notice.execution_id, notice.parent_execution_id, notice.depth, notice.cursor) == (
                "child", "execution", 1, captured.cursor,
            )
            pending = asyncio.create_task(anext(watch))
        else:
            assert not pending.done()
        first_child_event.set()
        event = await asyncio.wait_for(pending, 1)
        assert isinstance(event, ExecutionTreeEvent)
        assert (event.execution_id, event.depth, event.event.durable_seq) == ("child", 1, 1)
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await watch.aclose()
    assert not active and not broker._subscriptions


@pytest.mark.asyncio
@pytest.mark.parametrize("topology", [False, True])
async def test_watch_authorizes_a_child_discovered_as_parent_stream_ends(topology: bool) -> None:
    handle, reader, events, broker, active = _handle()
    reader.root = replace(reader.root, event_seq=0)
    reader.child = replace(reader.child, event_seq=0)
    admitted = False
    denied_child = False

    async def children(execution_id: str, *, principal: Principal) -> tuple[ExecutionView, ...]:
        nonlocal denied_child
        if execution_id == "child":
            denied_child = True
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        return (reader.child,) if admitted else ()

    async def stream(
        execution_id: str, *, principal: Principal, after_event_seq: int = 0,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        nonlocal admitted
        if execution_id == "execution":
            admitted = True
            return
        yield ExecutionStreamEvent("child", 1, "MODEL_REQUEST_STARTED", {})

    reader.list_children = children
    events.stream = stream
    captured = await handle.capture_progress()
    assert [node.execution_id for node in captured.nodes] == ["execution"]
    observed = []
    watch = handle.watch_progress(cursor=captured.cursor) if topology else handle.watch(cursor=captured.cursor)
    with pytest.raises(AIError) as caught:
        async for event in watch:
            observed.append(event)
    assert caught.value.code is ErrorCode.AUTHORIZATION_DENIED
    assert denied_child
    assert not observed
    assert not active and not broker._subscriptions


@pytest.mark.asyncio
async def test_progress_watch_announces_zero_event_child_found_at_final_discovery() -> None:
    handle, reader, events, broker, active = _handle()
    reader.root = replace(reader.root, event_seq=0)
    reader.child = replace(reader.child, event_seq=0)
    admitted = False

    async def children(execution_id: str, *, principal: Principal) -> tuple[ExecutionView, ...]:
        return (reader.child,) if execution_id == "execution" and admitted else ()

    async def stream(
        execution_id: str, *, principal: Principal, after_event_seq: int = 0,
    ) -> AsyncIterator[ExecutionStreamEvent]:
        nonlocal admitted
        await reader.inspect(execution_id, principal=principal)
        if execution_id == "execution":
            admitted = True
        for event in ():
            yield event

    reader.list_children = children
    events.stream = stream
    captured = await handle.capture_progress()
    observed = [item async for item in handle.watch_progress(cursor=captured.cursor)]
    assert observed == [ExecutionDiscovered("child", "execution", reader.child.agent_id,
                                            reader.child.parent_invocation_id, 1, captured.cursor)]
    recaptured = await handle.capture_progress()
    assert [node.execution_id for node in recaptured.nodes] == ["execution", "child"]
    assert [item async for item in handle.watch_progress(cursor=recaptured.cursor)] == []
    assert not active and not broker._subscriptions
