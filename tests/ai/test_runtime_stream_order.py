#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.runtime._execution_publication import _RuntimeExecutionPublication
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TypeVar

import pytest
import linktools.ai.execution.events as event_module
from linktools.ai.persistence.commands import TerminalConversationWrite
from linktools.ai.agent import AgentBindingContract
from linktools.ai.agent._output import bind_output
from linktools.ai.core import (
    ExecutionDeltaType,
    ExecutionEventType,
    ExecutionLineageKind,
    ExecutionStatus,
    Page,
    Principal,
    StopReason,
    TaskStatus,
    UsageMetrics,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.execution import TaskGraphRunEvent
from linktools.ai.task.engine import TaskGraphRun
from linktools.ai.execution.events import (
    DefaultEventService,
    ExecutionDelta,
    LiveExecutionEventBroker,
    _LiveEvent,
)
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.runtime._pending_turn import _PendingExecutionTurns
from linktools.ai.execution.tree import ExecutionTreeBroker, ExecutionTreeStreamer
from linktools.ai.observe.cursors import decode_graph_watch_cursor
from linktools.ai.execution import (
    ExecutionEvent,
    ExecutionTreeEvent,
    ExecutionView,
    ModelInteractionReadBoundary,
    TaskGraphProjection,
)
from linktools.ai.persistence.commands import StateCommands
from linktools.ai.persistence.contracts import (
    ExecutionCancelRequestCommit,
    ExecutionEventAppend,
    ExecutionRecord,
    ExecutionTerminalCommit,
    ExecutionTerminalCommitResult,
    ResultRecord,
)
from linktools.ai.spec import AgentSpec
from linktools.ai.task import (
    TaskEvent,
    TaskEventType,
    TaskGraphResult,
    TaskGraphState,
    TaskNode,
    TaskNodeView,
)
from ._runtime_test_helpers import execution_owner_fields


def _binding_contract() -> AgentBindingContract:
    output = bind_output()
    return AgentBindingContract(
        agent_spec=AgentSpec("default", model="default", tool_retries=3, output_retries=3),
        model_contract={"route_id": "default", "model_identity": "test:model"},
        selected=(),
        subagents=(),
        output_mode=output.mode,
        output_schema=output.schema_definition,
    )


def _execution(
    *,
    status: ExecutionStatus = ExecutionStatus.STARTED,
    revision: int = 0,
    event_seq: int = 0,
) -> ExecutionRecord:
    now = datetime.now(timezone.utc)
    return ExecutionRecord(
        restart_checkpoints=True,
        durable_trace=True,
        execution_id="execution",
        session_id=None,
        parent_execution_id=None,
        root_execution_id="execution",
        previous_execution_id=None,
        fork_base_execution_id=None,
        lineage_kind=ExecutionLineageKind.RUN,
        status=status,
        revision=revision,
        event_seq=event_seq,
        agent_run_seq=0,
        error_code=None,
        safe_error_details={},
        created_at=now,
        updated_at=now,
        mode="run",
        planning=False,
        thinking=False,
        binding=_binding_contract(),
        **execution_owner_fields(),
    )


class _AllowAll:
    async def authorize(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


_ValueT = TypeVar("_ValueT")


class _ReadStateStore:
    async def read(self, callback: Callable[[object], Awaitable[_ValueT]]) -> _ValueT:
        return await callback(None)


class _ExecutionReader:
    def __init__(self, execution: ExecutionRecord) -> None:
        self.execution = execution
        self.state_store = _ReadStateStore()

    async def get_header(self, execution_id: str, *, tenant_id: str) -> object:
        del execution_id, tenant_id
        return object()

    async def get(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord:
        del execution_id, tenant_id
        return self.execution


class _EventReader:
    def __init__(self, pages: dict[int, tuple[ExecutionEvent, ...]]) -> None:
        self.pages = pages
        self.started: asyncio.Event | None = None
        self.release: asyncio.Event | None = None

    async def list(
        self,
        execution_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        limit: int,
    ) -> Page[ExecutionEvent]:
        del execution_id, tenant_id, limit
        if self.started is not None and after_event_seq == 0:
            self.started.set()
            assert self.release is not None
            await self.release.wait()
        return Page(self.pages.get(after_event_seq, ()), None)


def _service(
    execution: ExecutionRecord,
    events: _EventReader,
    broker: LiveExecutionEventBroker,
) -> DefaultEventService:
    return DefaultEventService(
        _ExecutionReader(execution),
        events,
        _AllowAll(),
        lambda execution_id, tenant_id: None,
        broker,
    )


@pytest.mark.asyncio
async def test_unconfirmed_terminal_event_converges_to_durable_tail() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=None,
    )
    broker.complete("execution")
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, event_seq=1),
        _EventReader(
            {0: (ExecutionEvent("execution", 1, "EXECUTION_SUCCEEDED", {}),)}
        ),
        broker,
    )

    streamed = [
        event
        async for event in service.stream(
            "execution",
            principal=Principal("owner", "tenant"),
        )
    ]

    assert len(streamed) == 1
    assert streamed[0].durable_seq is None
    assert streamed[0].event_type == ExecutionEventType.EXECUTION_SUCCEEDED


@pytest.mark.asyncio
async def test_unconfirmed_completion_rejects_missing_durable_tail() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=None,
    )
    broker.complete("execution")
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, event_seq=1),
        _EventReader({}),
        broker,
    )

    with pytest.raises(AIError) as raised:
        async for _ in service.stream(
            "execution",
            principal=Principal("owner", "tenant"),
        ):
            pass

    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("late_producer", (False, True))
async def test_graph_wait_does_not_wait_for_observer_completion(late_producer: bool) -> None:
    principal = Principal("owner", "tenant")
    broker = LiveExecutionEventBroker()
    if not late_producer:
        broker.prepare_local_producer("execution")
        broker.register_local_producer("execution", 0)
    executions = _ExecutionReader(_execution(event_seq=1))
    events = _EventReader(
        {0: (ExecutionEvent("execution", 1, "EXECUTION_STARTED", {}),)}
    )
    execution_service = DefaultEventService(
        executions,
        events,
        _AllowAll(),
        lambda execution_id, tenant_id: None,
        broker,
    )
    waiter_release = asyncio.Event()
    graph_terminal_release = asyncio.Event()
    observed_live = asyncio.Event()
    observed_durable = asyncio.Event()
    observed_terminal = asyncio.Event()
    now = datetime.now(timezone.utc)
    terminal_graph_event = TaskEvent(
        1,
        "graph",
        2,
        TaskEventType.GRAPH_CHANGED,
        now,
        TaskStatus.SUCCEEDED,
        previous_status=TaskStatus.RUNNING,
    )

    class GraphService:
        async def state(
            self,
            graph_id: str,
            *,
            principal: Principal,
        ) -> TaskGraphState:
            del principal
            state = TaskNodeView(
                graph_id,
                "node",
                (),
                TaskStatus.SUCCEEDED if waiter_release.is_set() else TaskStatus.WAITING,
                None,
                1,
                None,
                None,
                None,
                None,
                "execution",
            )
            return TaskGraphState(
                graph_id,
                TaskStatus.SUCCEEDED if waiter_release.is_set() else TaskStatus.RUNNING,
                (TaskNode("node"),),
                (state,),
                2 if waiter_release.is_set() else 1,
            )

        async def wait(
            self,
            graph_id: str,
            *,
            principal: Principal,
            timeout_seconds: float | None = None,
        ) -> TaskGraphState:
            del principal, timeout_seconds
            await waiter_release.wait()
            return TaskGraphState(graph_id, TaskStatus.SUCCEEDED, (), ())

        async def list_events(self, graph_id: str, *, principal: Principal,
                              after_event_seq: int = 0, limit: int = 100):
            values = (TaskEvent(1, graph_id, 1, TaskEventType.NODE_CHANGED, now,
                TaskStatus.WAITING, previous_status=TaskStatus.RUNNING,
                node_id="node", fence=1, execution_id="execution"),)
            if waiter_release.is_set():
                values = (*values, terminal_graph_event)
            return Page(tuple(value for value in values if value.event_seq > after_event_seq)[:limit])

        async def stream_events(
            self,
            graph_id: str,
            *,
            principal: Principal,
            after_event_seq: int = 0,
        ) -> AsyncIterator[TaskEvent]:
            del principal, after_event_seq
            yield TaskEvent(
                1,
                graph_id,
                1,
                TaskEventType.NODE_CHANGED,
                now,
                TaskStatus.WAITING,
                previous_status=TaskStatus.RUNNING,
                node_id="node",
                fence=1,
                execution_id="execution",
            )
            await graph_terminal_release.wait()
            yield terminal_graph_event

    async def watch_tree(
        execution_id: str,
        *,
        principal: Principal,
        after_event_seqs: Mapping[str, int] | None = None,
        include_content: bool = False,
        ready: asyncio.Event | None = None,
        include_descendants: bool = True,
    ) -> AsyncIterator[ExecutionTreeEvent]:
        del after_event_seqs, include_content
        if ready is not None:
            ready.set()
        async for event in execution_service.stream(execution_id, principal=principal):
            yield ExecutionTreeEvent(
                execution_id,
                "agent",
                ExecutionLineageKind.RUN,
                None,
                execution_id,
                None,
                0,
                event,
            )

    class ExecutionService:
        async def inspect(self, execution_id: str, *, principal: Principal):
            del principal
            assert execution_id == "execution"
            return ExecutionView(
                "execution",
                "agent",
                executions.execution.status,
                ExecutionLineageKind.RUN,
                None,
                "execution",
                None, agent_run_seq=executions.execution.agent_run_seq, created_at=executions.execution.created_at,
                event_seq=executions.execution.event_seq,
            )

        async def list_children(self, execution_id: str, *, principal: Principal):
            return ()

    async def subscribe_model_interactions(execution_id: str, *, principal: Principal):
        return None

    async def capture_model_interaction_cutoffs(execution_id: str, *, principal: Principal):
        return ModelInteractionReadBoundary((), (), True, True)

    runtime = SimpleNamespace(
        namespace="watch-test",
        graph=GraphService(),
        executions=ExecutionService(),
        history=SimpleNamespace(subscribe_model_interactions=subscribe_model_interactions,
            capture_model_interaction_cutoffs=capture_model_interaction_cutoffs),
        _ensure_open=lambda: None,
        _register_observation=lambda session: None,
        _release_observation=lambda session: None,
    )
    # These synthetic nodes have no Agent task declarations to bind.
    runtime._bind_graph_history = lambda state: None
    runtime._inspect_execution = runtime.executions.inspect
    runtime._history = runtime.history
    streamer = ExecutionTreeStreamer(runtime.executions, execution_service, ExecutionTreeBroker())
    runtime._capture_execution_tree = streamer.capture
    runtime._replay_execution_tree = streamer.replay
    run = TaskGraphRun(
        runtime,
        runtime.graph,
        "graph",
        principal,
        watch_tree,
    )
    observed: list[TaskGraphRunEvent] = []

    async def observer(event: TaskGraphRunEvent) -> None:
        observed.append(event)
        if isinstance(event.event, ExecutionTreeEvent) and event.event.event.durable_seq is not None:
            observed_durable.set()
        if (
            isinstance(event.event, ExecutionTreeEvent)
            and event.event.event.durable_seq is None
        ):
            observed_live.set()
        if event.event == terminal_graph_event:
            observed_terminal.set()

    async def observe() -> None:
        events = run.watch(include_content=True)
        try:
            async for item in events:
                await observer(item)
        finally:
            await events.aclose()

    observing = None
    if late_producer:
        observing = asyncio.create_task(observe())
        await asyncio.wait_for(observed_durable.wait(), 5)
        broker.register_local_producer("execution", 1)
    broker.publish_event(
        "execution",
        "EXECUTION_STARTED",
        {},
        durable_seq=1,
    )
    broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "live graph output"))
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=None,
    )
    if observing is None:
        observing = asyncio.create_task(observe())
    await asyncio.wait_for(observed_live.wait(), 5)
    assert any(isinstance(item.event, ExecutionTreeEvent)
               and item.event.event.payload.get("text") == "live graph output" for item in observed)

    executions.execution = _execution(
        status=ExecutionStatus.SUCCEEDED,
        event_seq=2,
    )
    events.pages[1] = (
        ExecutionEvent("execution", 2, "EXECUTION_SUCCEEDED", {}),
    )
    waiter_release.set()
    result = (await asyncio.wait_for(run.wait(), 1)).result

    assert result.status is TaskStatus.SUCCEEDED
    assert not observed_terminal.is_set()
    assert not observing.done()

    broker.complete("execution")
    graph_terminal_release.set()
    await asyncio.wait_for(observing, 1)

    assert observed_terminal.is_set()
    assert terminal_graph_event in [item.event for item in observed if isinstance(item.event, TaskEvent)]
    assert isinstance(observed[-1].event, TaskGraphProjection)
    assert observed[-1].event.phase == "final"
    assert observed[-1].cursor is not None
    assert decode_graph_watch_cursor("watch-test", "tenant", "graph", observed[-1].cursor,
        include_content=True) == (2, {"node": {"execution": 2}})


@pytest.mark.asyncio
async def test_live_semantic_events_keep_agent_source_order() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 1)
    live = broker.claim_local_producer("execution")
    assert live is not None
    broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "before"))
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
        durable_seq=None,
    )
    broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "after"))
    broker.confirm_events("execution", first_event_seq=2, count=1)
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {"agent_run_id": "run"},
        durable_seq=3,
    )
    broker.complete("execution")
    items = [item async for item in live]
    assert isinstance(items[0], ExecutionDelta) and items[0].content == "before"
    assert isinstance(items[1], _LiveEvent)
    assert items[1].event_type == ExecutionEventType.TOOL_CALL_STARTED
    assert items[1].durable_seq == 2
    assert isinstance(items[2], ExecutionDelta) and items[2].content == "after"
    assert isinstance(items[3], _LiveEvent)
    assert items[3].event_type == ExecutionEventType.EXECUTION_SUCCEEDED
    assert items[3].durable_seq == 3


@pytest.mark.asyncio
async def test_live_durable_terminal_publication_is_idempotent() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    live = broker.claim_local_producer("execution")
    assert live is not None
    payload = {"agent_run_id": "run"}

    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        payload,
        durable_seq=1,
    )
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        payload,
        durable_seq=1,
    )
    with pytest.raises(AIError) as error:
        broker.publish_event(
            "execution",
            ExecutionEventType.EXECUTION_FAILED,
            {"error_code": "internal_error"},
            durable_seq=1,
        )
    assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR

    broker.complete("execution")
    items = [item async for item in live]
    assert len(items) == 1


@pytest.mark.asyncio
async def test_public_stream_emits_pending_semantic_event_immediately() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    service = _service(_execution(), _EventReader({}), broker)
    principal = Principal("user", "tenant", "user")
    iterator = service.stream(
        "execution",
        principal=principal,
    ).__aiter__()

    pending = asyncio.create_task(anext(iterator))
    await asyncio.sleep(0)
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
        durable_seq=None,
    )
    event = await asyncio.wait_for(pending, timeout=1.0)
    assert event.durable_seq is None
    assert event.event_type == ExecutionEventType.TOOL_CALL_STARTED

    await iterator.aclose()


@pytest.mark.asyncio
async def test_live_overflow_skips_semantic_events_already_emitted_ephemerally() -> None:
    event_count = event_module._QUEUE_LIMIT + 2
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    events = _EventReader({})
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=event_count, event_seq=event_count),
        events,
        broker,
    )
    principal = Principal("user", "tenant", "user")
    iterator = service.stream(
        "execution",
        principal=principal,
    ).__aiter__()

    first_task = asyncio.create_task(anext(iterator))
    await asyncio.sleep(0)
    first_payload = {"call_id": "call-1", "tool_name": "tool"}
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        first_payload,
        durable_seq=None,
    )
    first = await asyncio.wait_for(first_task, timeout=1.0)
    assert first.durable_seq is None
    assert first.payload == first_payload

    broker.confirm_events("execution", first_event_seq=1, count=1)
    durable = tuple(
        ExecutionEvent(
            "execution",
            sequence,
            ExecutionEventType.EXECUTION_SUCCEEDED
            if sequence == event_count
            else ExecutionEventType.TOOL_CALL_STARTED,
            {}
            if sequence == event_count
            else {"call_id": f"call-{sequence}", "tool_name": "tool"},
        )
        for sequence in range(1, event_count + 1)
    )
    events.pages[0] = durable
    for event in durable[1:]:
        broker.publish_event(
            event.execution_id,
            event.event_type,
            event.payload,
            durable_seq=event.event_seq,
        )
    broker.complete("execution")

    remaining = [item async for item in iterator]
    assert [item.durable_seq for item in remaining] == list(range(2, event_count + 1))
    assert remaining[-1].event_type == ExecutionEventType.EXECUTION_SUCCEEDED


@pytest.mark.asyncio
async def test_live_broker_durable_overflow_switches_to_repository_replay() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    for sequence in range(1, event_module._QUEUE_LIMIT + 2):
        broker.publish_event(
            "execution",
            ExecutionEventType.TOOL_CALL_STARTED,
            {"call_id": f"call-{sequence}", "tool_name": "tool"},
            durable_seq=sequence,
        )

    assert "execution" in broker._replay_required
    assert "execution" not in broker._buffers


@pytest.mark.asyncio
async def test_live_broker_bounds_slow_subscribers_and_pending_events() -> None:
    event_count = event_module._QUEUE_LIMIT + 2
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    first = broker.claim_local_producer("execution")
    second = broker.subscribe("execution")
    assert first is not None

    for index in range(event_count):
        broker.publish_event(
            "execution",
            ExecutionEventType.TOOL_CALL_STARTED,
            {"call_id": f"call-{index}", "tool_name": "tool"},
            durable_seq=None,
        )

    assert first.replay_required
    assert second.replay_required
    assert len(first._queue) == 1
    assert len(second._queue) == 1
    assert broker._pending_event_counts["execution"] == event_count

    await broker.wait_for_activity("execution")
    broker.publish(
        ExecutionDelta(
            "execution",
            ExecutionDeltaType.ASSISTANT_TEXT_DELTA,
            "discarded-after-replay",
        )
    )
    assert not broker._activity["execution"].is_set()
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "late-call", "tool_name": "tool"},
        durable_seq=None,
    )
    assert not broker._activity["execution"].is_set()

    broker.confirm_events("execution", first_event_seq=1, count=event_count + 1)
    assert broker._activity["execution"].is_set()
    assert "execution" not in broker._pending_event_counts
    await first.close()
    await second.close()


@pytest.mark.asyncio
async def test_live_overflow_replays_all_durable_events_without_loss() -> None:
    event_count = event_module._QUEUE_LIMIT + 2
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    durable = tuple(
        ExecutionEvent(
            "execution",
            sequence,
            ExecutionEventType.EXECUTION_SUCCEEDED
            if sequence == event_count
            else ExecutionEventType.TOOL_CALL_STARTED,
            {}
            if sequence == event_count
            else {"call_id": f"call-{sequence}", "tool_name": "tool"},
        )
        for sequence in range(1, event_count + 1)
    )
    for event in durable:
        broker.publish_event(
            event.execution_id,
            event.event_type,
            event.payload,
            durable_seq=event.event_seq,
        )
    broker.complete("execution")

    service = _service(
        _execution(
            status=ExecutionStatus.SUCCEEDED,
            revision=event_count,
            event_seq=event_count,
        ),
        _EventReader({0: durable}),
        broker,
    )
    principal = Principal("user", "tenant", "user")
    streamed = [
        item
        async for item in service.stream(
            "execution",
            principal=principal,
        )
    ]

    assert [item.durable_seq for item in streamed] == list(range(1, event_count + 1))
    assert streamed[-1].event_type == ExecutionEventType.EXECUTION_SUCCEEDED


@pytest.mark.asyncio
async def test_cancel_batches_pending_audit_in_one_sql_mutation(tmp_path: Path) -> None:
    state = Persistence(PersistenceStorage.from_root(tmp_path / "runtime", exclusive_writer=True))
    await state.initialize(namespace="stream-order", tenant_id="tenant")
    try:
        now = datetime.now(timezone.utc)
        execution = _execution()
        await state.execution.executions.create(execution)
        from sqlalchemy import event
        engine = state.execution.executions.state_store.context.engine
        transactions = set()

        def written(connection, cursor, statement, parameters, context, many):
            if statement.lstrip().split()[0].upper() in {"INSERT", "UPDATE", "DELETE"}:
                transactions.add(connection.get_transaction())

        event.listen(engine.sync_engine, "before_cursor_execute", written)
        pending = (
            ExecutionEventAppend(ExecutionEventType.ASSISTANT_PART_COMPLETED, {"part": "text"}),
            ExecutionEventAppend(
                ExecutionEventType.TOOL_CALL_STARTED,
                {"call_id": "call", "tool_name": "tool"},
            ),
        )
        committed = await state.execution.executions.request_cancel(
            ExecutionCancelRequestCommit("execution", 0, 0, "cancel-op", now),
            pending_events=pending,
        )
        event.remove(engine.sync_engine, "before_cursor_execute", written)
        assert len(transactions) == 1 and None not in transactions
        assert committed.status is ExecutionStatus.CANCELLING
        assert committed.revision == 3
        assert committed.event_seq == 3
        page = await state.execution.events.list(
            "execution",
            tenant_id="tenant",
            after_event_seq=0,
            limit=10,
        )
        assert [event.event_seq for event in page.items] == [1, 2, 3]
        assert [event.event_type for event in page.items] == [
            ExecutionEventType.ASSISTANT_PART_COMPLETED,
            ExecutionEventType.TOOL_CALL_STARTED,
            ExecutionEventType.CANCEL_REQUESTED,
        ]
    finally:
        await state.close()


@pytest.mark.asyncio
async def test_cancel_terminal_race_is_conflict_not_integrity() -> None:
    terminal = _execution(status=ExecutionStatus.SUCCEEDED, revision=1, event_seq=1)

    class _ExecutionRepo:
        tenant_id = "tenant"
        state_store = _ReadStateStore()

        async def request_cancel(
            self,
            commit: ExecutionCancelRequestCommit,
            *,
            pending_events: tuple[ExecutionEventAppend, ...] = (),
        ) -> ExecutionRecord:
            del commit, pending_events
            raise AIError(ErrorCode.STORAGE_CONFLICT)

        async def get(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord:
            del execution_id, tenant_id
            return terminal

    class _Events:
        async def list(
            self,
            execution_id: str,
            *,
            tenant_id: str,
            after_event_seq: int,
            limit: int,
        ) -> Page[object]:
            del execution_id, tenant_id, after_event_seq, limit
            event = SimpleNamespace(
                event_seq=1,
                event_type=ExecutionEventType.EXECUTION_SUCCEEDED,
                payload={},
            )
            return Page((event,), None)

    commands = StateCommands(
        _ExecutionRepo(),
        namespace="stream-order",
        events=_Events(),
        background_tasks=set(),
    )
    with pytest.raises(AIError) as caught:
        await commands.commit_cancel_checkpoint(
            ExecutionCancelRequestCommit(
                "execution",
                0,
                0,
                "cancel-op",
                datetime.now(timezone.utc),
            ),
            expected_status=ExecutionStatus.STARTED,
        )
    assert caught.value.code is ErrorCode.STORAGE_CONFLICT


@pytest.mark.asyncio
async def test_cancel_local_bookkeeping_survives_caller_cancellation() -> None:
    broker = LiveExecutionEventBroker()
    broker.register_local_producer("execution", 0)
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
        durable_seq=None,
    )
    pending = ExecutionEventAppend(
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
    )
    committed = _execution(status=ExecutionStatus.CANCELLING, revision=2, event_seq=2)

    class _Commands:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def commit_cancel_checkpoint(
            self,
            commit: ExecutionCancelRequestCommit,
            *,
            expected_status: ExecutionStatus,
            audit_events: tuple[ExecutionEventAppend, ...],
            producer_generation: int | None = None,
            background_tasks: set[asyncio.Task[object]] | None = None,
        ) -> ExecutionRecord:
            del commit, expected_status, background_tasks
            assert producer_generation == 1
            assert audit_events == (pending,)
            self.started.set()
            await self.release.wait()
            return committed

    commands = _Commands()
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend._execution_buffer = None
    backend._pending_turns = _PendingExecutionTurns()
    backend._tenant_id = "tenant"
    backend._namespace = "stream-order"
    backend._agent_run_lifecycle = SimpleNamespace(
        latest_local_producer_generation=lambda *, execution_id: 1,
    )
    backend._checkpoint_tasks = set()
    backend._execution_durable_tasks = {}
    backend._execution = SimpleNamespace(executions=_ExecutionReader(replace(
        _execution(), agent_run_seq=1, producer_generation=1, producer_claim_id="claim",
    )))
    backend._live_broker = broker
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=backend._pending_turns, buffer=None, broker=broker, events=None, tenant_id="tenant",
    )
    backend.publication.pending_events = {"execution": [pending]}
    backend._runtime_commands = commands
    backend._metric_recorder = None
    commit = ExecutionCancelRequestCommit(
        "execution",
        0,
        0,
        "cancel-op",
        datetime.now(timezone.utc),
    )
    task = asyncio.create_task(
        backend.commit_cancel_checkpoint(commit, expected_status=ExecutionStatus.STARTED)
    )
    await commands.started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    owners = tuple(backend._checkpoint_tasks)
    assert len(owners) == 1
    assert "execution" in backend.publication.pending_events
    commands.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.gather(*owners)
    assert not backend._checkpoint_tasks
    assert "execution" not in backend.publication.pending_events
    live = broker.subscribe("execution")
    first = await live.__anext__()
    second = await live.__anext__()
    await live.close()
    assert isinstance(first, _LiveEvent) and first.durable_seq == 1
    assert isinstance(second, _LiveEvent)
    assert second.event_type == ExecutionEventType.CANCEL_REQUESTED
    assert second.durable_seq == 2


@pytest.mark.asyncio
async def test_terminal_local_bookkeeping_survives_caller_cancellation() -> None:
    broker = LiveExecutionEventBroker()
    broker.register_local_producer("execution", 0)
    broker.publish_event(
        "execution",
        ExecutionEventType.ASSISTANT_PART_COMPLETED,
        {"part": "text"},
        durable_seq=None,
    )
    pending = ExecutionEventAppend(ExecutionEventType.ASSISTANT_PART_COMPLETED, {"part": "text"})
    current = _execution()
    terminal = replace(
        current,
        status=ExecutionStatus.FAILED,
        revision=2,
        event_seq=2,
        error_code=ErrorCode.EXECUTION_FAILED.value,
        safe_error_details={},
    )
    result = ResultRecord(
        output=None,
        stop_reason=StopReason.ERROR,
        usage=UsageMetrics(),
        created_at=datetime.now(timezone.utc),
    )
    commit = ExecutionTerminalCommit(
        0,
        0,
        terminal,
        result,
        ExecutionEventType.EXECUTION_FAILED,
        {
            "error_code": ErrorCode.EXECUTION_FAILED.value,
            "safe_error_details": {},
        },
    )
    committed = ExecutionTerminalCommitResult(terminal, result)

    class _Commands:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def commit_terminal_checkpoint(
            self,
            actual: ExecutionTerminalCommit,
            *,
            conversation: TerminalConversationWrite,
            expected_execution: ExecutionRecord | None = None,
            audit_events: tuple[ExecutionEventAppend, ...],
            background_tasks: set[asyncio.Task[object]] | None = None,
            turn_fence=None,
        ) -> ExecutionTerminalCommitResult:
            del conversation, background_tasks, expected_execution, turn_fence
            assert actual is commit
            assert audit_events == (pending,)
            self.started.set()
            await self.release.wait()
            return committed

    commands = _Commands()
    backend = object.__new__(LocalExecutionBackend)
    backend.pending_execution_ops = _RuntimePendingExecution(backend)
    backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
    backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
    backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
    backend._execution_buffer = None
    backend._tenant_id = "tenant"
    backend.turn_lifecycle.owners = {}
    backend._checkpoint_tasks = set()
    backend._execution_durable_tasks = {}
    backend._live_broker = broker
    backend._pending_turns = _PendingExecutionTurns()
    backend.publication = _RuntimeExecutionPublication(
        pending_turns=backend._pending_turns, buffer=None, broker=broker, events=None, tenant_id="tenant",
    )
    backend.publication.pending_events = {"execution": [pending]}
    backend._runtime_commands = commands
    backend._terminal_events = {}
    published = []
    backend._terminal_publication = published.append
    backend._metric_recorder = None
    live = broker.subscribe("execution")
    task = asyncio.create_task(backend.commit_terminal_checkpoint(commit, session_id=None))
    await commands.started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    owners = tuple(backend._checkpoint_tasks)
    assert len(owners) == 1
    assert "execution" in backend.publication.pending_events
    commands.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.gather(*owners)
    assert not backend._checkpoint_tasks
    assert "execution" not in backend.publication.pending_events
    assert published == [terminal]
    first = await live.__anext__()
    second = await live.__anext__()
    await live.close()
    assert isinstance(first, _LiveEvent) and first.durable_seq == 1
    assert isinstance(second, _LiveEvent)
    assert second.event_type == ExecutionEventType.EXECUTION_FAILED
    assert second.durable_seq == 2


@pytest.mark.asyncio
async def test_live_observers_apply_utf8_budget_independently() -> None:
    broker = LiveExecutionEventBroker(max_bytes=7)
    broker.register_local_producer("execution", 0)
    fast = broker.subscribe("execution")
    slow = broker.subscribe("execution")
    try:
        for text in ("中", "éé", "文"):
            broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, text))
            item = await fast.__anext__()
            assert isinstance(item, ExecutionDelta)
            assert item.content == text
        broker.complete("execution")
        remaining = [item async for item in slow]
        assert all(isinstance(item, ExecutionDelta) for item in remaining)
        assert [(item.content, item.start_offset) for item in remaining] == [("éé", 1), ("文", 3)]
        assert remaining[-1].stream_truncated
    finally:
        await fast.close()
        await slow.close()


@pytest.mark.asyncio
async def test_late_observer_replays_confirmed_event_between_coalesced_utf8_deltas() -> None:
    execution_id = "execution"
    broker = LiveExecutionEventBroker(max_bytes=96)
    broker.prepare_local_producer(execution_id)
    broker.register_local_producer(execution_id, 3)
    for text in ("中", "🙂"):
        broker.publish(ExecutionDelta(execution_id, ExecutionDeltaType.ASSISTANT_TEXT_DELTA, text))
    broker.publish_event(execution_id, ExecutionEventType.TOOL_CALL_FINISHED, {}, durable_seq=None)
    broker.confirm_events(execution_id, first_event_seq=4, count=1)
    for text in ("é", "文"):
        broker.publish(ExecutionDelta(execution_id, ExecutionDeltaType.ASSISTANT_TEXT_DELTA, text))

    claimed = broker.claim_local_producer(execution_id)
    assert claimed is not None
    late = broker.subscribe(execution_id)
    broker.complete(execution_id)
    try:
        for observer in (claimed, late):
            first, event, last = [item async for item in observer]
            assert isinstance(first, ExecutionDelta) and isinstance(last, ExecutionDelta)
            assert (first.content, first.start_offset, first.stream_truncated) == ("中🙂", 0, False)
            assert isinstance(event, _LiveEvent) and event.durable_seq == 4
            assert event.event_type == ExecutionEventType.TOOL_CALL_FINISHED
            assert (last.content, last.start_offset, last.stream_truncated) == ("é文", 2, False)
    finally:
        await claimed.close()
        await late.close()


@pytest.mark.asyncio
async def test_second_subscriber_pins_buffer_during_durable_prefix() -> None:
    broker = LiveExecutionEventBroker()
    broker.register_local_producer("execution", 1)
    base = ExecutionEvent("execution", 1, ExecutionEventType.EXECUTION_STARTED, {})
    events = _EventReader({0: (base,)})
    events.started = asyncio.Event()
    events.release = asyncio.Event()
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=2, event_seq=2),
        events,
        broker,
    )
    principal = Principal("user", "tenant", "user")

    async def collect() -> list[object]:
        return [item async for item in service.stream("execution", principal=principal)]

    task = asyncio.create_task(collect())
    await events.started.wait()
    broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "live"))
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=2,
    )
    broker.complete("execution")
    events.release.set()
    streamed = await task
    assert streamed[0].durable_seq == 1
    assert streamed[1].durable_seq is None
    assert streamed[1].payload["text"] == "live"
    assert streamed[2].durable_seq == 2
    assert streamed[2].event_type == ExecutionEventType.EXECUTION_SUCCEEDED


@pytest.mark.asyncio
async def test_local_completion_without_terminal_is_integrity_error() -> None:
    broker = LiveExecutionEventBroker()
    broker.register_local_producer("execution", 0)
    service = _service(_execution(), _EventReader({}), broker)
    principal = Principal("user", "tenant", "user")

    async def collect() -> list[object]:
        return [item async for item in service.stream("execution", principal=principal)]

    task = asyncio.create_task(collect())
    for _ in range(20):
        if broker._subscriptions.get("execution"):
            break
        await asyncio.sleep(0)
    broker.complete("execution")
    with pytest.raises(AIError) as caught:
        await task
    assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_durable_stream_stops_when_terminal_cursor_already_seen() -> None:
    broker = LiveExecutionEventBroker()
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=2, event_seq=2),
        _EventReader({}),
        broker,
    )
    principal = Principal("user", "tenant", "user")
    streamed = [
        item
        async for item in service.stream(
            "execution",
            principal=principal,
            after_event_seq=2,
        )
    ]
    assert streamed == []


@pytest.mark.asyncio
async def test_local_stream_skips_already_seen_terminal_and_stops() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=1,
    )
    broker.complete("execution")
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=1, event_seq=1),
        _EventReader({}),
        broker,
    )
    principal = Principal("user", "tenant", "user")
    streamed = [
        item
        async for item in service.stream(
            "execution",
            principal=principal,
            after_event_seq=1,
        )
    ]
    assert streamed == []
    assert not broker.is_local_producer("execution")


@pytest.mark.asyncio
async def test_fast_completed_prepared_abort_releases_live_state() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    broker.publish(
        ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "buffered")
    )
    broker.complete("execution")
    assert broker.is_local_producer("execution")
    broker.abandon_prepared_local_producer("execution")
    assert not broker.is_local_producer("execution")
    assert "execution" not in broker._buffers
    assert "execution" not in broker._completed
    assert "execution" not in broker._prepared


@pytest.mark.asyncio
async def test_reconnect_aligns_to_confirmed_cursor_before_replaying_deltas() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 1)
    broker.publish(
        ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "before")
    )
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
        durable_seq=None,
    )
    broker.publish(
        ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "after")
    )
    service = _service(_execution(revision=1, event_seq=1), _EventReader({}), broker)
    principal = Principal("user", "tenant", "user")
    iterator = service.stream(
        "execution",
        principal=principal,
        after_event_seq=2,
    ).__aiter__()
    first_task = asyncio.create_task(anext(iterator))
    await asyncio.sleep(0)
    assert not first_task.done()

    broker.confirm_events("execution", first_event_seq=2, count=1)
    first = await asyncio.wait_for(first_task, timeout=1.0)
    assert first.durable_seq is None
    assert first.event_type is ExecutionDeltaType.ASSISTANT_TEXT_DELTA
    assert first.payload["text"] == "after"

    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=3,
    )
    broker.complete("execution")
    terminal = await asyncio.wait_for(anext(iterator), timeout=1.0)
    assert terminal.durable_seq == 3
    assert terminal.event_type == ExecutionEventType.EXECUTION_SUCCEEDED
    with pytest.raises(StopAsyncIteration):
        await anext(iterator)


@pytest.mark.asyncio
async def test_reconnect_after_terminal_cursor_does_not_replay_deltas() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 1)
    broker.publish(
        ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "before")
    )
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
        durable_seq=2,
    )
    broker.publish(
        ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "after")
    )
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=3,
    )
    broker.complete("execution")
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=3, event_seq=3),
        _EventReader({}),
        broker,
    )
    principal = Principal("user", "tenant", "user")
    streamed = [
        item
        async for item in service.stream(
            "execution",
            principal=principal,
            after_event_seq=3,
        )
    ]
    assert streamed == []


@pytest.mark.asyncio
async def test_durable_stream_rejects_sequence_gap() -> None:
    broker = LiveExecutionEventBroker()
    gap = ExecutionEvent(
        "execution",
        2,
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
    )
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=2, event_seq=2),
        _EventReader({0: (gap,)}),
        broker,
    )
    principal = Principal("user", "tenant", "user")
    with pytest.raises(AIError) as caught:
        _ = [item async for item in service.stream("execution", principal=principal)]
    assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.asyncio
async def test_concurrent_cancel_winner_is_conflict_not_integrity() -> None:
    winner = _execution(
        status=ExecutionStatus.CANCELLING,
        revision=1,
        event_seq=1,
    )

    class _ExecutionRepo:
        tenant_id = "tenant"
        state_store = _ReadStateStore()

        async def request_cancel(
            self,
            commit: ExecutionCancelRequestCommit,
            *,
            pending_events: tuple[ExecutionEventAppend, ...] = (),
        ) -> ExecutionRecord:
            del commit, pending_events
            raise AIError(ErrorCode.STORAGE_CONFLICT)

        async def get(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord:
            del execution_id, tenant_id
            return winner

    class _Events:
        async def list(
            self,
            execution_id: str,
            *,
            tenant_id: str,
            after_event_seq: int,
            limit: int,
        ) -> Page[ExecutionEvent]:
            del execution_id, tenant_id, after_event_seq, limit
            return Page(
                (
                    ExecutionEvent(
                        "execution",
                        1,
                        ExecutionEventType.CANCEL_REQUESTED,
                        {"operation_id": "other-cancel"},
                    ),
                ),
                None,
            )

    commands = StateCommands(
        _ExecutionRepo(),
        namespace="stream-order",
        events=_Events(),
        background_tasks=set(),
    )
    with pytest.raises(AIError) as caught:
        await commands.commit_cancel_checkpoint(
            ExecutionCancelRequestCommit(
                "execution",
                0,
                0,
                "our-cancel",
                datetime.now(timezone.utc),
            ),
            expected_status=ExecutionStatus.STARTED,
        )
    assert caught.value.code is ErrorCode.STORAGE_CONFLICT


@pytest.mark.asyncio
async def test_revision_only_cancel_race_is_conflict_not_integrity() -> None:
    advanced = _execution(
        status=ExecutionStatus.STARTED,
        revision=1,
        event_seq=0,
    )

    class _ExecutionRepo:
        tenant_id = "tenant"
        state_store = _ReadStateStore()

        async def request_cancel(
            self,
            commit: ExecutionCancelRequestCommit,
            *,
            pending_events: tuple[ExecutionEventAppend, ...] = (),
        ) -> ExecutionRecord:
            del commit, pending_events
            raise AIError(ErrorCode.STORAGE_CONFLICT)

        async def get(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord:
            del execution_id, tenant_id
            return advanced

    class _Events:
        async def list(
            self,
            execution_id: str,
            *,
            tenant_id: str,
            after_event_seq: int,
            limit: int,
        ) -> Page[ExecutionEvent]:
            del execution_id, tenant_id, after_event_seq, limit
            return Page((), None)

    commands = StateCommands(
        _ExecutionRepo(),
        namespace="stream-order",
        events=_Events(),
        background_tasks=set(),
    )
    with pytest.raises(AIError) as caught:
        await commands.commit_cancel_checkpoint(
            ExecutionCancelRequestCommit(
                "execution",
                0,
                0,
                "cancel-op",
                datetime.now(timezone.utc),
            ),
            expected_status=ExecutionStatus.STARTED,
        )
    assert caught.value.code is ErrorCode.STORAGE_CONFLICT


@pytest.mark.asyncio
async def test_cancel_readback_accepts_own_suffix_after_revision_only_advance() -> None:
    advanced = _execution(
        status=ExecutionStatus.CANCELLING,
        revision=2,
        event_seq=1,
    )

    class _ExecutionRepo:
        tenant_id = "tenant"
        state_store = _ReadStateStore()

        async def request_cancel(
            self,
            commit: ExecutionCancelRequestCommit,
            *,
            pending_events: tuple[ExecutionEventAppend, ...] = (),
        ) -> ExecutionRecord:
            del commit, pending_events
            raise AIError(ErrorCode.STORAGE_UNAVAILABLE)

        async def get(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord:
            del execution_id, tenant_id
            return advanced

    class _Events:
        async def list(
            self,
            execution_id: str,
            *,
            tenant_id: str,
            after_event_seq: int,
            limit: int,
        ) -> Page[ExecutionEvent]:
            del execution_id, tenant_id, after_event_seq, limit
            return Page(
                (
                    ExecutionEvent(
                        "execution",
                        1,
                        ExecutionEventType.CANCEL_REQUESTED,
                        {"operation_id": "cancel-op"},
                    ),
                ),
                None,
            )

    commands = StateCommands(
        _ExecutionRepo(),
        namespace="stream-order",
        events=_Events(),
        background_tasks=set(),
    )
    committed = await commands.commit_cancel_checkpoint(
        ExecutionCancelRequestCommit(
            "execution",
            0,
            0,
            "cancel-op",
            datetime.now(timezone.utc),
        ),
        expected_status=ExecutionStatus.STARTED,
    )
    assert committed is advanced


@pytest.mark.asyncio
async def test_local_replay_timeout_keeps_waiting_on_python310_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    broker.publish_event(
        "execution",
        ExecutionEventType.TOOL_CALL_STARTED,
        {"call_id": "call", "tool_name": "tool"},
        durable_seq=None,
    )
    broker.publish_event(
        "execution",
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
        durable_seq=2,
    )
    service = _service(
        _execution(status=ExecutionStatus.SUCCEEDED, revision=2, event_seq=2),
        _EventReader({}),
        broker,
    )
    principal = Principal("user", "tenant", "user")
    calls = 0

    async def wait_for(awaitable: object, timeout: float) -> None:
        nonlocal calls
        del timeout
        close = getattr(awaitable, "close", None)
        if close is not None:
            close()
        calls += 1
        if calls == 1:
            raise asyncio.TimeoutError
        broker.confirm_events("execution", first_event_seq=1, count=1)

    monkeypatch.setattr(event_module.asyncio, "wait_for", wait_for)
    streamed = [
        item
        async for item in service.stream(
            "execution",
            principal=principal,
            after_event_seq=1,
        )
    ]

    assert calls == 2
    assert len(streamed) == 1
    assert streamed[0].durable_seq == 2
    assert streamed[0].event_type == ExecutionEventType.EXECUTION_SUCCEEDED
    broker.complete("execution")


@pytest.mark.asyncio
async def test_remote_durable_polling_does_not_retain_broker_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = LiveExecutionEventBroker()
    terminal = ExecutionEvent(
        "execution",
        1,
        ExecutionEventType.EXECUTION_SUCCEEDED,
        {},
    )

    class _PollingEvents:
        def __init__(self) -> None:
            self.calls = 0

        async def list(
            self,
            execution_id: str,
            *,
            tenant_id: str,
            after_event_seq: int,
            limit: int,
        ) -> Page[ExecutionEvent]:
            del execution_id, tenant_id, after_event_seq, limit
            self.calls += 1
            return Page((), None) if self.calls == 1 else Page((terminal,), None)

    delays: list[float] = []

    async def expire(awaitable: Awaitable[None], timeout: float) -> None:
        delays.append(timeout)
        pending = asyncio.ensure_future(awaitable)
        await asyncio.sleep(0)
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        raise asyncio.TimeoutError

    monkeypatch.setattr(event_module.asyncio, "wait_for", expire)
    events = _PollingEvents()
    service = DefaultEventService(
        _ExecutionReader(_execution()),
        events,  # type: ignore[arg-type]
        _AllowAll(),
        lambda execution_id, tenant_id: None,
        broker,
    )
    principal = Principal("user", "tenant", "user")

    streamed = [
        item
        async for item in service.stream(
            "execution",
            principal=principal,
        )
    ]

    assert [item.durable_seq for item in streamed] == [1]
    assert delays == [1.0]
    assert broker._activity == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor,corruption", tuple(
    (cursor, corruption)
    for cursor in (0, 1)
    for corruption in (None, "missing_confirmation", "different_confirmation", "missing_prefix")
    if cursor == 0 or corruption != "missing_prefix"
))
async def test_live_forward_gap_requires_exact_canonical_evidence(cursor: int, corruption: str | None) -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    request = ExecutionEvent("execution", 1, ExecutionEventType.CANCEL_REQUESTED, {"operation_id": "cancel"})
    tool = ExecutionEvent("execution", 2, ExecutionEventType.TOOL_CALL_STARTED, {"call_id": "tool"})
    terminal = ExecutionEvent("execution", 3, ExecutionEventType.EXECUTION_CANCELLED, {})
    values = (request, tool, terminal)
    confirmation_sequence = 3 if cursor == 0 else 2

    class Reader(_EventReader):
        async def list(self, execution_id: str, *, tenant_id: str, after_event_seq: int, limit: int) -> Page[ExecutionEvent]:
            selected = tuple(value for value in values if value.event_seq > after_event_seq)
            if limit == 1 and after_event_seq == confirmation_sequence - 1:
                if corruption == "missing_confirmation":
                    return Page((), None)
                if corruption == "different_confirmation":
                    return Page((replace(selected[0], payload={"different": True}),), None)
            if corruption == "missing_prefix" and limit != 1:
                selected = selected[1:]
            return Page(selected[:limit], None)

    service = _service(_execution(status=ExecutionStatus.CANCELLED, revision=3, event_seq=3), Reader({}), broker)
    broker.publish_event("execution", tool.event_type, tool.payload, durable_seq=None)
    stream = service.stream("execution", principal=Principal("user", "tenant", "user"), after_event_seq=cursor)
    try:
        if cursor == 0:
            provisional = await stream.__anext__()
            assert provisional.durable_seq is None
        broker.confirm_events("execution", first_event_seq=2, count=1)
        broker.publish_event("execution", terminal.event_type, terminal.payload, durable_seq=3)
        broker.complete("execution")
        assert broker.is_local_producer("execution")
        if corruption is not None:
            with pytest.raises(AIError) as raised:
                _ = [item async for item in stream]
            assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        else:
            events = [item async for item in stream]
            assert [item.durable_seq for item in events] == list(range(cursor + 1, 4))
            assert events[-1].event_type == ExecutionEventType.EXECUTION_CANCELLED
    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", (0, 1))
async def test_forward_control_gap_keeps_future_live_deltas(cursor: int) -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    broker.register_local_producer("execution", 0)
    control = ExecutionEvent("execution", 1, ExecutionEventType.CANCEL_REQUESTED, {"operation_id": "cancel"})
    tool = ExecutionEvent("execution", 2, ExecutionEventType.TOOL_CALL_STARTED, {"call_id": "tool"})
    broker.publish_event("execution", tool.event_type, tool.payload, durable_seq=2)
    broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "after control"))
    broker.publish_event("execution", ExecutionEventType.EXECUTION_CANCELLED, {}, durable_seq=3)
    broker.complete("execution")
    assert broker.is_local_producer("execution")
    service = _service(
        _execution(status=ExecutionStatus.CANCELLED, revision=3, event_seq=3),
        _EventReader({0: (control, tool), 1: (tool,)}), broker,
    )
    events = [item async for item in service.stream(
        "execution", principal=Principal("user", "tenant", "user"), after_event_seq=cursor,
    )]
    assert [item.durable_seq for item in events] == [*range(cursor + 1, 3), None, 3]
    assert events[-2].payload["text"] == "after control"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_observer", (False, True))
async def test_late_producer_wakes_backed_off_observer_and_preserves_cursor(
    monkeypatch: pytest.MonkeyPatch, cancel_observer: bool,
) -> None:
    waiting = asyncio.Event()

    class Broker(LiveExecutionEventBroker):
        async def wait_for_activity(self, execution_id: str) -> None:
            waiting.set()
            await super().wait_for_activity(execution_id)

    broker = Broker()
    wait_for_activity = event_module._wait_live_activity
    delays: list[float] = []

    async def wait_at_maximum_backoff(
        broker: LiveExecutionEventBroker, execution_id: str, *, timeout: float,
    ) -> None:
        delays.append(timeout)
        if timeout < 30:
            raise asyncio.TimeoutError
        await wait_for_activity(broker, execution_id, timeout=timeout)

    monkeypatch.setattr(event_module, "_wait_live_activity", wait_at_maximum_backoff)
    service = _service(_execution(event_seq=2), _EventReader({}), broker)
    stream = service.stream(
        "execution", principal=Principal("owner", "tenant"), after_event_seq=2,
    )
    pending = asyncio.create_task(anext(stream))
    try:
        await asyncio.wait_for(waiting.wait(), 1)
        assert delays[-1] == 30
        broker.register_local_producer("execution", 0)
        broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "already seen"))
        broker.publish_event("execution", ExecutionEventType.EXECUTION_STARTED, {}, durable_seq=1)
        broker.publish_event("execution", ExecutionEventType.TOOL_CALL_STARTED,
                             {"call_id": "call", "tool_name": "tool"}, durable_seq=2)
        broker.publish(ExecutionDelta("execution", ExecutionDeltaType.ASSISTANT_TEXT_DELTA, "new live text"))
        event = await asyncio.wait_for(pending, 1)
        assert event.durable_seq is None
        assert event.payload["text"] == "new live text"
        if cancel_observer:
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            await stream.aclose()
        assert not broker._subscriptions
        assert not broker._activity_waiters
    finally:
        pending.cancel()
        with suppress(asyncio.CancelledError):
            await pending
        await stream.aclose()
        broker.complete("execution")
    assert not broker._activity


@pytest.mark.asyncio
async def test_durable_terminal_commit_between_page_and_metadata_reads() -> None:
    broker = LiveExecutionEventBroker()
    committed = False
    terminal = ExecutionEvent("execution", 1, ExecutionEventType.EXECUTION_SUCCEEDED, {})

    class Events(_EventReader):
        async def list(self, execution_id: str, *, tenant_id: str,
                       after_event_seq: int, limit: int) -> Page[ExecutionEvent]:
            return Page((terminal,) if committed and after_event_seq < 1 else ())

    class Executions(_ExecutionReader):
        async def get(self, execution_id: str, *, tenant_id: str) -> ExecutionRecord:
            nonlocal committed
            committed = True
            broker.register_local_producer("execution", 0)
            broker.complete("execution")
            return _execution(status=ExecutionStatus.SUCCEEDED, revision=1, event_seq=1)

    service = DefaultEventService(
        Executions(_execution()), Events({}), _AllowAll(),
        lambda execution_id, tenant_id: None, broker,
    )
    events = [event async for event in service.stream("execution", principal=Principal("owner", "tenant"))]
    assert [event.durable_seq for event in events] == [1]
    assert events[0].event_type == ExecutionEventType.EXECUTION_SUCCEEDED
    assert not broker._subscriptions
    assert not broker._activity


@pytest.mark.asyncio
async def test_activity_waiter_cancellation_preserves_other_observer_wakeup() -> None:
    broker = LiveExecutionEventBroker()
    first = asyncio.create_task(broker.wait_for_activity("execution"))
    second = asyncio.create_task(broker.wait_for_activity("execution"))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    broker.register_local_producer("execution", 0)
    await asyncio.wait_for(second, 1)
    broker.complete("execution")
    assert not broker._activity
    assert not broker._activity_waiters


@pytest.mark.asyncio
async def test_activity_waiter_generations_release_independently() -> None:
    broker = LiveExecutionEventBroker()
    broker.prepare_local_producer("execution")
    first = asyncio.create_task(broker.wait_for_activity("execution"))
    await asyncio.sleep(0)
    broker.abandon_prepared_local_producer("execution")
    second = asyncio.create_task(broker.wait_for_activity("execution"))
    await asyncio.sleep(0)
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    await asyncio.wait_for(first, 1)
    assert not broker._activity
    assert not broker._activity_waiters


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["register", "handoff"])
async def test_local_only_observation_handles_admission_and_handoff_without_remote_poll(mode: str) -> None:
    from linktools.ai.execution.stream import local_execution_stream

    broker = LiveExecutionEventBroker()
    pending = asyncio.get_running_loop().create_future()
    authorization_started, authorize = asyncio.Event(), asyncio.Event()

    class Executions(_ExecutionReader):
        async def get_header(self, execution_id: str, *, tenant_id: str) -> object:
            authorization_started.set()
            await authorize.wait()
            return await super().get_header(execution_id, tenant_id=tenant_id)

    class Events(_EventReader):
        async def list(self, *args, **kwargs):
            pytest.fail("local-only observation must not poll remote events")

    if mode == "handoff":
        broker.register_local_producer("execution", 0)
    else:
        broker.prepare_local_producer("execution")
    service = DefaultEventService(
        Executions(_execution()), Events({}), _AllowAll(), lambda execution_id, tenant_id: None,
        broker, local_admission=(lambda _: pending) if mode == "register" else None,
    )

    async def observe():
        with local_execution_stream():
            return [event async for event in service.stream("execution", principal=Principal("owner", "tenant"))]

    assert service.has_local_producer("execution")
    task = asyncio.create_task(observe())
    try:
        await asyncio.wait_for(authorization_started.wait(), 1)
        if mode == "handoff":
            broker.handoff("execution")
        authorize.set()
        if mode == "register":
            await asyncio.sleep(0)
            assert not task.done()
            broker.register_local_producer("execution", 0)
            broker.publish_event("execution", ExecutionEventType.EXECUTION_SUCCEEDED, {}, durable_seq=1)
            broker.complete("execution")
            pending.set_result(None)
        events = await asyncio.wait_for(task, 2)
        assert [e.event_type for e in events] == (["EXECUTION_SUCCEEDED"] if mode == "register" else [])
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
