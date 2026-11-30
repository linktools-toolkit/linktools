#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable TaskGraph event history contracts."""

from linktools.ai.persistence import Persistence
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from ._task_test_helpers import admit_graph
from linktools.ai.core import Principal, TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_runtime_database
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.task import (
    DefaultTaskGraphService,
    TaskEventType,
    TaskGraph,
    TaskGraphAdmission,
    TaskGraphLimits,
    TaskGraphRequest,
    TaskExpanderRef,
    TaskNode,
    TaskTerminalRecord,
)
from linktools.ai.storage import FilesystemObjectStore
from sqlalchemy.ext.asyncio import create_async_engine


class _AllowAuthorization:
    async def authorize(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


class _OwnedWaiter:
    def owns_graph(self, graph_id: str, *, tenant_id: str) -> bool:
        del graph_id, tenant_id
        return True

    def graph_activity_generation(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> int:
        del graph_id, tenant_id
        return 1

    async def wait_graph_activity(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_generation: "int | None" = None,
    ) -> None:
        del graph_id, tenant_id, after_generation
        raise AssertionError("terminal event observation must not wait for local activity")


def _request(graph: TaskGraph) -> TaskGraphRequest:
    return TaskGraphRequest(
        graph,
        Principal("tester", "tenant"),
        f"submit:{graph.graph_id}",
        TaskGraphLimits(),
    )


def test_task_graph_topology_is_lexical_and_input_order_independent() -> None:
    first = TaskGraph(
        "first",
        (
            TaskNode("join", dependencies=("a", "b")),
            TaskNode("z"),
            TaskNode("b"),
            TaskNode("a"),
            TaskNode("tail", dependencies=("join",)),
        ),
    )
    second = TaskGraph(
        "second",
        (
            TaskNode("a"),
            TaskNode("tail", dependencies=("join",)),
            TaskNode("b"),
            TaskNode("z"),
            TaskNode("join", dependencies=("a", "b")),
        ),
    )

    assert first.topological_order() == second.topological_order() == (
        "a",
        "b",
        "join",
        "tail",
        "z",
    )


@pytest.mark.asyncio
async def test_task_admission_starts_contiguous_durable_event_history() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-admission", tenant_id="tenant")
    try:
        graph = TaskGraph(
            "event-admission",
            (
                TaskNode("root"),
                TaskNode("child", dependencies=("root",)),
            ),
        )
        await state.task.admissions.admit(
            TaskGraphAdmission.from_request(_request(graph)),
            graph,
        )

        page = await state.task.tasks.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )

        assert [event.event_seq for event in page.items] == [1]
        assert [event.event_type for event in page.items] == [
            TaskEventType.GRAPH_ADMITTED,
        ]
        assert page.items[0].status is TaskStatus.PENDING
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_task_graph_state_captures_event_high_water_with_state() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-graph_state-cutoff", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-graph_state-cutoff", (TaskNode("node"),))
        await admit_graph(state, graph)

        admitted = await repository.graph_state(
            graph.graph_id,
            tenant_id="tenant",
        )
        assert admitted is not None
        assert admitted.event_seq == 1

        await repository.claim(
            graph.graph_id,
            "node",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        running = await repository.graph_state(
            graph.graph_id,
            tenant_id="tenant",
        )
        assert running is not None
        assert running.node_states[0].status is TaskStatus.RUNNING
        assert running.event_seq == 2

        events = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
        assert events.items[-1].event_seq == running.event_seq
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_task_expansion_commits_topology_and_events_atomically() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-expansion", tenant_id="tenant")
    try:
        repository = state.task.tasks
        reference = TaskExpanderRef("application.expand", 1)
        graph = TaskGraph(
            "event-expansion",
            (TaskNode("root", expander=reference),),
        )
        await admit_graph(state, graph)
        lease = await repository.claim(
            graph.graph_id,
            "root",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        await repository.scheduler_state(graph.graph_id, tenant_id="tenant")
        expanded = (
            TaskNode("child-b", dependencies=("child-a",)),
            TaskNode("disconnected"),
            TaskNode("child-a"),
        )

        await repository.complete(
            lease,
            tenant_id="tenant",
            execution_id="execution-root",
            result_digest="a" * 64,
            expanded_nodes=expanded,
        )

        graph_state = await repository.graph_state(
            graph.graph_id,
            tenant_id="tenant",
        )
        assert graph_state is not None
        assert [node.node_id for node in graph_state.nodes] == [
            "child-a",
            "child-b",
            "disconnected",
            "root",
        ]
        assert graph_state.status is TaskStatus.PENDING
        assert graph_state.node_states[0].status is TaskStatus.READY
        assert graph_state.node_states[1].status is TaskStatus.PENDING

        events = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=3,
            limit=100,
        )
        assert [event.event_type for event in events.items] == [
            TaskEventType.NODE_CHANGED,
            TaskEventType.GRAPH_EXPANDED,
            TaskEventType.GRAPH_CHANGED,
        ]
        assert events.items[1].source_node_id == "root"
        assert events.items[1].added_node_ids == (
            "child-a",
            "child-b",
            "disconnected",
        )

        await repository.complete(
            None,
            tenant_id="tenant",
            execution_id="execution-root",
            result_digest="a" * 64,
            graph_id=graph.graph_id,
            node_id="root",
            expanded_nodes=(TaskNode("not-committed"),),
        )
        replayed = await repository.graph_state(
            graph.graph_id,
            tenant_id="tenant",
        )
        assert replayed is not None
        assert "not-committed" not in {node.node_id for node in replayed.nodes}
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("commit_unknown_at", ("before", "after"))
async def test_expansion_commit_unknown_preserves_atomic_readback_and_replay(
    monkeypatch: pytest.MonkeyPatch,
    commit_unknown_at: str,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace=f"task-expansion-unknown-{commit_unknown_at}", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph(
            f"expansion-unknown-{commit_unknown_at}",
            (TaskNode("root", expander=TaskExpanderRef("application.expand", 1)),),
        )
        await admit_graph(state, graph)
        lease = await repository.claim(
            graph.graph_id,
            "root",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        child = TaskNode("child", dependencies=("root",))
        store = repository.state_store
        original_mutate = store.mutate
        injected = False

        async def inject_commit_unknown(operation):
            nonlocal injected
            if not injected and commit_unknown_at == "before":
                injected = True
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
            result = await original_mutate(operation)
            if not injected and commit_unknown_at == "after":
                injected = True
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
            return result

        monkeypatch.setattr(store, "mutate", inject_commit_unknown)
        async def complete() -> TaskTerminalRecord:
            return await repository.complete(
                lease,
                tenant_id="tenant",
                execution_id="execution-root",
                result_digest="a" * 64,
                expanded_nodes=(child,),
            )

        if commit_unknown_at == "before":
            with pytest.raises(AIError) as unknown:
                await complete()
            assert unknown.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
            pending = await repository.graph_state(
                graph.graph_id,
                tenant_id="tenant",
            )
            assert pending is not None
            assert [node.node_id for node in pending.nodes] == ["root"]
            assert pending.node_states[0].status is TaskStatus.RUNNING
            monkeypatch.setattr(store, "mutate", original_mutate)
            terminal = await complete()
        else:
            terminal = await complete()
            assert terminal.status is TaskStatus.SUCCEEDED
            replay = await complete()
            assert replay.status is TaskStatus.SUCCEEDED

        assert terminal.status is TaskStatus.SUCCEEDED
        final = await repository.graph_state(
            graph.graph_id,
            tenant_id="tenant",
        )
        assert final is not None
        assert [node.node_id for node in final.nodes] == ["child", "root"]
        assert {node.node_id: node.status for node in final.node_states} == {
            "child": TaskStatus.PENDING,
            "root": TaskStatus.SUCCEEDED,
        }
        events = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
        assert sum(
            event.event_type is TaskEventType.GRAPH_EXPANDED
            for event in events.items
        ) == 1
    finally:
        await state.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expanded_nodes",
    (
        (TaskNode("root"),),
        (TaskNode("child"), TaskNode("child")),
    ),
)
async def test_task_expansion_rejects_node_id_collisions(
    expanded_nodes: tuple[TaskNode, ...],
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-expansion-collision", tenant_id="tenant")
    try:
        graph = TaskGraph(
            "expansion-collision",
            (
                TaskNode(
                    "root",
                    expander=TaskExpanderRef("application.expand", 1),
                ),
            ),
        )
        await admit_graph(state, graph)
        lease = await state.task.tasks.claim(
            graph.graph_id,
            "root",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )

        with pytest.raises(AIError) as raised:
            await state.task.tasks.complete(
                lease,
                tenant_id="tenant",
                execution_id="execution-root",
                result_digest="b" * 64,
                expanded_nodes=expanded_nodes,
            )
        assert raised.value.code is ErrorCode.TASK_DAG_INVALID
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_concurrent_task_expansions_retry_graph_header_cas() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-expansion-concurrent", tenant_id="tenant")
    try:
        reference = TaskExpanderRef("application.expand", 1)
        graph = TaskGraph(
            "concurrent-expansion",
            (
                TaskNode("source-a", expander=reference),
                TaskNode("source-b", expander=reference),
            ),
        )
        await admit_graph(state, graph)
        repository = state.task.tasks
        leases = await asyncio.gather(
            repository.claim(
                graph.graph_id,
                "source-a",
                tenant_id="tenant",
                owner="worker-a",
                lease_seconds=30,
            ),
            repository.claim(
                graph.graph_id,
                "source-b",
                tenant_id="tenant",
                owner="worker-b",
                lease_seconds=30,
            ),
        )
        await asyncio.gather(
            repository.complete(
                leases[0],
                tenant_id="tenant",
                execution_id="execution-a",
                result_digest="c" * 64,
                expanded_nodes=(TaskNode("child-a"),),
            ),
            repository.complete(
                leases[1],
                tenant_id="tenant",
                execution_id="execution-b",
                result_digest="d" * 64,
                expanded_nodes=(TaskNode("child-b"),),
            ),
        )

        graph_state = await repository.graph_state(
            graph.graph_id,
            tenant_id="tenant",
        )
        assert graph_state is not None
        assert {node.node_id for node in graph_state.nodes} == {
            "child-a",
            "child-b",
            "source-a",
            "source-b",
        }
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_task_event_page_accepts_maximum_limit() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-max-limit", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-max-limit", (TaskNode("node"),))
        await admit_graph(state, graph)

        page = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=1000,
        )

        assert [event.event_seq for event in page.items] == [1]
        assert page.next_cursor is None
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_empty_graph_create_is_terminal_from_first_event() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-empty", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-empty", ())

        view = await admit_graph(state, graph)
        page = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )

        assert view.status is TaskStatus.SUCCEEDED
        assert len(page.items) == 1
        assert page.items[0].event_type is TaskEventType.GRAPH_ADMITTED
        assert page.items[0].status is TaskStatus.SUCCEEDED
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_node_event_mutations_do_not_read_full_graph_graph_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-local-mutations", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-local-mutations", (TaskNode("node"),))
        await admit_graph(state, graph)

        async def forbidden_graph_state(*args: object, **kwargs: object):
            del args, kwargs
            raise AssertionError("node event mutation must not scan the full graph")

        monkeypatch.setattr(
            repository, "_graph_state_in_transaction", forbidden_graph_state
        )

        lease = await repository.claim(
            graph.graph_id,
            "node",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        await repository.complete(
            lease,
            tenant_id="tenant",
            execution_id="execution-local",
            result_digest="e" * 64,
        )
        page = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=1,
            limit=100,
        )

        assert [event.event_seq for event in page.items] == [2, 3, 4]
        assert page.items[0].event_type is TaskEventType.NODE_CHANGED
        assert page.items[1].event_type is TaskEventType.NODE_CHANGED
        assert page.items[2].event_type is TaskEventType.GRAPH_CHANGED
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_task_event_history_records_semantic_changes_but_not_heartbeat() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-transitions", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-transitions", (TaskNode("node"),))
        await admit_graph(state, graph)
        initial = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
        assert [event.event_seq for event in initial.items] == [1]

        lease = await repository.claim(
            graph.graph_id,
            "node",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        claimed = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=initial.items[-1].event_seq,
            limit=100,
        )
        assert [event.event_seq for event in claimed.items] == [2]
        assert claimed.items[0].event_type is TaskEventType.NODE_CHANGED
        assert claimed.items[0].previous_status is TaskStatus.READY
        assert claimed.items[0].status is TaskStatus.RUNNING
        assert claimed.items[0].owner == "worker"
        assert claimed.items[0].fence == 1

        await repository.scheduler_state(graph.graph_id, tenant_id="tenant")
        running = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=claimed.items[-1].event_seq,
            limit=100,
        )
        assert [event.event_seq for event in running.items] == [3]
        assert running.items[0].event_type is TaskEventType.GRAPH_CHANGED
        assert running.items[0].previous_status is TaskStatus.PENDING
        assert running.items[0].status is TaskStatus.RUNNING

        renewed = await repository.renew(
            lease,
            tenant_id="tenant",
            lease_seconds=30,
        )
        after_renew = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=running.items[-1].event_seq,
            limit=100,
        )
        assert after_renew.items == ()

        await repository.handoff_execution(
            renewed,
            tenant_id="tenant",
            execution_id="execution-1",
        )
        await repository.complete(
            None,
            tenant_id="tenant",
            execution_id="execution-1",
            result_digest="a" * 64,
            graph_id=graph.graph_id,
            node_id="node",
        )
        terminal = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=running.items[-1].event_seq,
            limit=100,
        )
        assert [event.event_seq for event in terminal.items] == [4, 5, 6]
        assert terminal.items[0].execution_id == "execution-1"
        assert terminal.items[0].status is TaskStatus.WAITING
        assert terminal.items[1].previous_status is TaskStatus.WAITING
        assert terminal.items[1].status is TaskStatus.SUCCEEDED
        assert terminal.items[1].owner is None
        assert terminal.items[1].result_digest == "a" * 64
        assert terminal.items[2].event_type is TaskEventType.GRAPH_CHANGED
        assert terminal.items[2].previous_status is TaskStatus.RUNNING
        assert terminal.items[2].status is TaskStatus.SUCCEEDED
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_idempotent_admission_projection_repair_emits_graph_change() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-admission-repair", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-admission-repair", (TaskNode("node"),))
        admission = TaskGraphAdmission.from_request(_request(graph))
        await state.task.admissions.admit(admission, graph)
        lease = await repository.claim(
            graph.graph_id,
            "node",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        await repository.complete(
            lease,
            tenant_id="tenant",
            execution_id="execution-node",
            result_digest="f" * 64,
        )
        before = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
        assert before.items[-1].event_type is TaskEventType.GRAPH_CHANGED
        assert before.items[-1].status is TaskStatus.SUCCEEDED

        repaired = await state.task.admissions.admit(admission, graph)
        after = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=before.items[-1].event_seq,
            limit=100,
        )

        assert repaired.status is TaskStatus.SUCCEEDED
        assert not after.items
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_task_event_page_reads_latest_only_for_empty_cursor_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-page-reads", tenant_id="tenant")
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-page-reads", (TaskNode("node"),))
        await admit_graph(state, graph)
        service = DefaultTaskGraphService(
            SimpleNamespace(tasks=repository),
            _AllowAuthorization(),
        )
        latest_event = repository.latest_event
        latest_calls = 0

        async def _counted_latest_event(
            graph_id: str,
            *,
            tenant_id: str,
        ):
            nonlocal latest_calls
            latest_calls += 1
            return await latest_event(graph_id, tenant_id=tenant_id)

        monkeypatch.setattr(repository, "latest_event", _counted_latest_event)

        first = await service.list_events(
            graph.graph_id,
            principal=Principal("tester", "tenant"),
        )
        assert [event.event_seq for event in first.items] == [1]
        assert latest_calls == 0

        tail = await service.list_events(
            graph.graph_id,
            principal=Principal("tester", "tenant"),
            after_event_seq=first.items[-1].event_seq,
        )
        assert tail.items == ()
        assert latest_calls == 1
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_terminal_event_stream_replays_from_durable_seq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="task-event-terminal-stream", tenant_id="tenant")
    stream = None
    try:
        repository = state.task.tasks
        graph = TaskGraph("event-terminal-stream", (TaskNode("node"),))
        await admit_graph(state, graph)
        lease = await repository.claim(
            graph.graph_id,
            "node",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        await repository.complete(
            lease,
            tenant_id="tenant",
            execution_id="execution-node",
            result_digest="b" * 64,
        )
        await repository.scheduler_state(graph.graph_id, tenant_id="tenant")
        durable = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
        assert durable.items[-1].status is TaskStatus.SUCCEEDED
        assert durable.items[-1].event_type is TaskEventType.GRAPH_CHANGED

        list_events = repository.list_events
        latest_event = repository.latest_event
        list_calls = 0
        latest_calls = 0

        async def _counted_list_events(
            graph_id: str,
            *,
            tenant_id: str,
            after_event_seq: int,
            limit: int,
        ):
            nonlocal list_calls
            list_calls += 1
            return await list_events(
                graph_id,
                tenant_id=tenant_id,
                after_event_seq=after_event_seq,
                limit=limit,
            )

        async def _counted_latest_event(
            graph_id: str,
            *,
            tenant_id: str,
        ):
            nonlocal latest_calls
            latest_calls += 1
            return await latest_event(graph_id, tenant_id=tenant_id)

        monkeypatch.setattr(repository, "list_events", _counted_list_events)
        monkeypatch.setattr(repository, "latest_event", _counted_latest_event)
        service = DefaultTaskGraphService(
            SimpleNamespace(tasks=repository),
            _AllowAuthorization(),
            local_waiter=_OwnedWaiter(),
        )
        stream = service.stream_events(
            graph.graph_id,
            principal=Principal("tester", "tenant"),
            after_event_seq=2,
        )
        replayed = [event async for event in stream]

        assert replayed == list(durable.items[2:])
        assert [event.event_seq for event in replayed] == list(
            range(3, durable.items[-1].event_seq + 1)
        )
        assert list_calls == 1
        assert latest_calls == 0
    finally:
        if stream is not None:
            await stream.aclose()
        await state.close()


@pytest.mark.asyncio
async def test_sqlite_task_event_history_survives_reopen(tmp_path: Path) -> None:
    database = tmp_path / "task-events.sqlite"
    engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
    try:
        await provision_runtime_database(engine)
    finally:
        await engine.dispose()

    graph = TaskGraph("sqlite-task-events", (TaskNode("node"),))
    state = PersistenceStorage.sqlite(
        database,
        object_store=FilesystemObjectStore(tmp_path / "objects"),
    )
    state = Persistence(state)
    await state.initialize(namespace="task-event-sqlite", tenant_id="tenant")
    try:
        repository = state.task.tasks
        await admit_graph(state, graph)
        lease = await repository.claim(
            graph.graph_id,
            "node",
            tenant_id="tenant",
            owner="worker",
            lease_seconds=30,
        )
        await repository.fail(
            lease,
            tenant_id="tenant",
            error_code="TASK_NODE_FAILED",
            error_digest="c" * 64,
        )
        await repository.scheduler_state(graph.graph_id, tenant_id="tenant")
        before = await repository.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
    finally:
        await state.close()

    reopened = PersistenceStorage.sqlite(
        database,
        object_store=FilesystemObjectStore(tmp_path / "objects"),
    )
    reopened = Persistence(reopened)
    await reopened.initialize(namespace="task-event-sqlite", tenant_id="tenant")
    try:
        after = await reopened.task.tasks.list_events(
            graph.graph_id,
            tenant_id="tenant",
            after_event_seq=0,
            limit=100,
        )
        assert after.items == before.items
        assert [event.event_seq for event in after.items] == list(
            range(1, len(after.items) + 1)
        )
        assert after.items[-1].status is TaskStatus.FAILED
        assert after.items[-1].event_type is TaskEventType.GRAPH_CHANGED
    finally:
        await reopened.close()
