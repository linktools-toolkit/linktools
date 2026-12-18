#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent Task definition views and execution entry points."""

from __future__ import annotations

import asyncio
import math
import secrets
import uuid
from copy import copy
from contextlib import aclosing, asynccontextmanager
from functools import partial
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from linktools.types import MISSING, MissingType

from ...asset import AssetStoreReader
from ...execution.handle import ExecutionBinding
from ...core.defaults import DEFAULTS
from ...core import (AuthorizationPolicy, CorrelationData, ExecutionContext, PrincipalKind, PromptLimits, ToolEffects,
    TenantAuthorizationPolicy, canonical_sha256, overlay_correlation, principal_identity_payload, validate_idempotency_key, validate_tenant_id)
from ...persistence import Persistence, PersistenceDomain, PersistenceStorage
from ...observe import MetricRecorderProvider, MetricsControl, MetricFlushResult
from ...storage import StorageRetentionMode
from ...task import (
    DefaultTaskGraphService,
    LocalTaskGraphLauncher,
    TaskMetricProjector,
    TaskGraphRequest,
    CancelGraphRequest,
    RecoverGraphRequest,
)
from ...execution import TaskExecutionService
from ...persistence.commands import StoredExecutionManagementAdapter
from ...execution.events import DefaultEventService
from ...execution.tree import ExecutionTreeBroker, ExecutionTreeStreamer
from ...execution.coordinator import ExecutionStreamCoordinator
from ...inputs import ExecutionInputMaterializer
from ...observe.service import MetricsService
from ...persistence.objects import ObjectKeyFactory
from ._runner import TaskNodeExecutor
from ...inputs import TaskGraphBindingCaptureStore
from ...inputs import InputCaptures
from ...observe.stream import ObservationSession, await_stream_cleanup, validate_timeout
from ._run import _CancelSettlement
from ...execution import Execution
from ...execution import ExecutionView, ExecutionTreeEvent, CancelExecutionResult, CancelExecutionRequest
from linktools.core import environ

_logger = environ.get_logger("ai.task.engine")

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, TypeVar

from ...core import JsonValue
from ...task import TaskGraphState
from ._agent import AgentTaskRunner
from ...core import BudgetUsage, RunBudget, Page, Principal
from ...errors import AIError, ErrorCode
from ...task import (
    Task,
    TaskExpander,
    TaskExpanderRef,
    TaskGraph,
    TaskGraphInspection,
    TaskGraphLimits,
    TaskGraphResult,
    TaskNode,
    TaskNodeInfo,
    TaskRef,
    TaskGraphSubmission,
    TaskSubmissionRef,
    TaskSubmissionResult,
    TaskSubmissionCancellation,
)
from ._run import TaskGraphRun
from ._history import TaskHistory
from ._reads import TaskExecutionReads

if TYPE_CHECKING:
    from ...runtime.agent_execution import AgentExecutionPort

AppT = TypeVar("AppT")
_ResultT = TypeVar("_ResultT")




class TaskEngine(Generic[AppT]):
    """An independent task-graph producer over borrowed or explicitly owned persistence."""

    def __init__(
        self, *definitions: Task[AppT, object] | TaskExpander,
        persistence: Persistence,
        context: ExecutionContext[AppT] | None = None,
        authorization: AuthorizationPolicy | None = None,
        metrics: MetricRecorderProvider | None = None,
        asset_sources: Mapping[str, AssetStoreReader] | None = None,
        model_refresh_interval_seconds: float | MissingType = MISSING,
        stream_reconnect_attempts: int | MissingType = MISSING,
        observation_close_timeout_seconds: float | MissingType = MISSING,
    ) -> None:
        if not isinstance(persistence, Persistence) or not persistence.ready:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        if context is not None and not isinstance(context, ExecutionContext):
            raise TypeError("context must be ExecutionContext")
        if metrics is not None and not isinstance(metrics, MetricRecorderProvider):
            raise TypeError("metrics must be MetricRecorderProvider or None")
        if model_refresh_interval_seconds is MISSING:
            model_refresh_interval_seconds = DEFAULTS["task"]["model_refresh_interval_seconds"]
        if stream_reconnect_attempts is MISSING:
            stream_reconnect_attempts = DEFAULTS["task"]["stream_reconnect_attempts"]
        if observation_close_timeout_seconds is MISSING:
            observation_close_timeout_seconds = DEFAULTS["stream"]["close_timeout_seconds"]
        if (isinstance(model_refresh_interval_seconds, bool)
                or not isinstance(model_refresh_interval_seconds, (int, float))
                or not math.isfinite(model_refresh_interval_seconds)
                or model_refresh_interval_seconds <= 0):
            raise ValueError("model_refresh_interval_seconds must be finite and positive")
        self._model_refresh_interval_seconds = float(model_refresh_interval_seconds)
        if type(stream_reconnect_attempts) is not int or stream_reconnect_attempts < 0:
            raise ValueError("stream_reconnect_attempts must be a non-negative integer")
        self._stream_reconnect_attempts = stream_reconnect_attempts
        validate_timeout(observation_close_timeout_seconds, positive=True)
        self._observation_close_timeout_seconds = float(observation_close_timeout_seconds)
        self._persistence = persistence
        self._context = ExecutionContext(None) if context is None else context
        self._authorization = TenantAuthorizationPolicy() if authorization is None else authorization
        self._tasks, self._expanders = self._definition_maps(definitions)
        self._declarations = self._tasks
        for definition in self._declarations.values():
            port = definition.agent_execution
            if port is not None:
                port.validate_persistence(persistence)
        self._owner = self
        self._closed = False
        self._notifying_closed = False
        self._close_callbacks: deque[Callable[[TaskEngine[AppT]], None]] = deque()
        self._closing = False
        self._evaluation_borrowers: dict[object, TaskEngine[AppT]] = {}
        self._owned_persistence: Persistence | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._observation_sessions: set[ObservationSession] = set()
        self._cancel_settlements: set[_CancelSettlement] = set()
        self._default_principal = Principal("task-engine", self.tenant_id, PrincipalKind.LOCAL_TRUSTED.value)
        self._task_admissions = persistence.task.admissions
        self._budgets = persistence.execution.budgets
        self._history = None
        self._agent_execution_ports = {}
        key_factory = ObjectKeyFactory(self.namespace)
        self._execution_service = TaskExecutionService(
            persistence.execution, self._authorization,
            port=StoredExecutionManagementAdapter(
                persistence.execution, persistence.object_store(PersistenceDomain.EXECUTION),
                object_key_factory=key_factory, object_reader=persistence.read_object,
            ),
            sessions=persistence.conversation.sessions, task_admissions=persistence.task.admissions,
            release_terminal=persistence.retention.release_execution_handoff,
        )
        self._execution_reads = TaskExecutionReads(self._execution_service, self._agent_execution_ports)
        self._history = (TaskHistory(self._execution_service, self._agent_execution_ports)
                         if any(task.agent_execution is not None for task in self._declarations.values()) else None)
        self._input_materializer = ExecutionInputMaterializer(
            None, PromptLimits(), object_store=persistence.object_store(PersistenceDomain.TASK),
            object_key_factory=key_factory,
            object_domain=PersistenceDomain.TASK,
        )
        self._input_captures = InputCaptures.from_persistence(
            persistence, authorization=self._authorization, execution=self._execution_reads,
            materializer=self._input_materializer, asset_sources=asset_sources,
        )
        self._tasks = MappingProxyType({key: self._bind_agent_task(value) for key, value in self._tasks.items()})
        self._task_node_runtime = TaskNodeExecutor(
            self._execution_service, namespace=self.namespace, app=self.context.app,
            execution_reads=self._execution_reads,
            authorization=self._authorization, task_state=persistence.task.tasks,
            task_admissions=persistence.task.admissions, execution_state=persistence.execution.executions,
            budgets=persistence.execution.budgets, task_objects=persistence.object_store(PersistenceDomain.TASK),
            artifact_state=persistence.artifact, artifact_objects=persistence.object_store(PersistenceDomain.ARTIFACT),
            object_key_factory=key_factory,
            binding_captures=TaskGraphBindingCaptureStore(self.namespace, persistence.task.tasks.state_store),
            tasks=tuple(self._tasks.values()), expanders=tuple(self._expanders.values()),
            input_captures=self._input_captures, input_materializer=self._input_materializer,
            task_durable=persistence.plan.route(PersistenceDomain.TASK).retention is StorageRetentionMode.DURABLE,
            execution_durable=persistence.plan.route(PersistenceDomain.EXECUTION).retention is StorageRetentionMode.DURABLE,
        )
        self._metrics = None if metrics is None else MetricsService(metrics)
        if self._metrics is None:
            self._metrics_control = MetricsControl.disabled()
        else:
            self._metrics.configure_runtime_dimensions(self._context.metric_dimensions)
            self._metrics_control = MetricsControl(self._metrics.status, partial(self._flush_metrics, self._metrics))
        metric_projector = None if self._metrics is None else TaskMetricProjector(
            persistence.task.tasks, self._metrics, source_namespace=self.namespace,
            admissions=persistence.task.admissions,
        )
        self._launcher = LocalTaskGraphLauncher(
            persistence.task.tasks, self._task_node_runtime,
            owner=f"task-engine:{uuid.uuid4().hex}",
            acquire_execution_hold=self._execution_reads.acquire_dependency_hold,
            release_execution_hold=self._execution_reads.release_dependency_hold,
            metric_projector=metric_projector,
        )
        event = DefaultEventService(
            persistence.execution.executions, persistence.execution.events, self._authorization,
            lambda *args, **kwargs: None,
        )
        self._tree_streamer = ExecutionTreeStreamer(
            self._execution_reads, ExecutionStreamCoordinator(self._execution_reads, event), ExecutionTreeBroker(),
        )

        self._execution_binding = ExecutionBinding(
            namespace=self.namespace, service=self._execution_service,
            ensure_open=self._ensure_open, register_observation=self._register_observation,
            release_observation=self._release_observation,
            capture_tree=self._capture_execution_tree, replay_tree=self._replay_execution_tree,
            observation_close_timeout_seconds=self._observation_close_timeout_seconds,
        )
        self._graph_service = DefaultTaskGraphService(
            persistence.task, self._authorization, self._launcher,
            local_waiter=self._launcher, preflight=self._task_node_runtime,
            bound_execution_recovery=self._task_node_runtime,
            metric_projector=metric_projector,
        )
        self._release_persistence = persistence.bind_task_engine()

    @property
    def observation_close_timeout_seconds(self) -> float:
        """Default cleanup budget for observing runs owned by this engine."""
        return self._observation_close_timeout_seconds

    @property
    def model_refresh_interval_seconds(self) -> float:
        """Fallback metadata refresh period; local notifications remain immediate."""
        return self._model_refresh_interval_seconds

    @property
    def metrics(self) -> MetricsControl:
        return self._metrics_control

    async def _flush_metrics(self, recorder: MetricsService, *, timeout_seconds: float) -> MetricFlushResult:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        if not await self._graph_service.flush_metric_projector(timeout_seconds=timeout_seconds):
            return MetricFlushResult(False, recorder.status())
        return await recorder.flush(timeout_seconds=max(0.0, deadline - loop.time()))

    def _bind_agent_task(self, task: Task[AppT]) -> Task[AppT]:
        return AgentTaskRunner.from_task(
            task,
            persistence=self.persistence,
            task_admissions=self._task_admissions,
            budgets=self._budgets,
            materializer=self._input_materializer,
            node_executor=lambda: self._task_node_runtime,
            execution_ports=self._agent_execution_ports,
        )


    @classmethod
    @asynccontextmanager
    async def open(
        cls, *definitions: Task[AppT, object] | TaskExpander,
        persistence: Persistence | None = None,
        storage: PersistenceStorage | None = None,
        namespace: str | None = None,
        tenant_id: str = "default",
        context: ExecutionContext[AppT] | None = None,
        authorization: AuthorizationPolicy | None = None,
        metrics: MetricRecorderProvider | None = None,
        asset_sources: Mapping[str, AssetStoreReader] | None = None,
        model_refresh_interval_seconds: float | MissingType = MISSING,
        stream_reconnect_attempts: int | MissingType = MISSING,
        observation_close_timeout_seconds: float | MissingType = MISSING,
    ) -> AsyncIterator["TaskEngine[AppT]"]:
        """Borrow supplied persistence or own storage explicitly opened here."""
        owned = persistence is None
        if owned:
            if storage is None or namespace is None:
                raise ValueError("storage and namespace are required without persistence")
            persistence = Persistence(storage)
            await persistence.initialize(namespace=namespace, tenant_id=validate_tenant_id(tenant_id))
        elif storage is not None or namespace is not None or tenant_id != "default":
            raise ValueError("persistence cannot be combined with storage, namespace or tenant_id")
        try:
            engine = cls(
                *definitions, persistence=persistence, context=context, authorization=authorization, metrics=metrics,
                asset_sources=asset_sources, model_refresh_interval_seconds=model_refresh_interval_seconds,
                stream_reconnect_attempts=stream_reconnect_attempts,
                observation_close_timeout_seconds=observation_close_timeout_seconds,
            )
        except BaseException as primary_error:
            if owned:
                try:
                    await await_stream_cleanup(persistence.close(), None)
                except BaseException as cleanup_error:
                    raise primary_error from cleanup_error
            raise
        if owned:
            engine._owned_persistence = persistence
        try:
            yield engine
        finally:
            await await_stream_cleanup(engine.close(), None)

    @classmethod
    def _definition_maps(
        cls, definitions: Sequence[Task[AppT, object] | TaskExpander],
    ) -> tuple[Mapping[tuple[str, int], Task[AppT, object]], Mapping[tuple[str, int], TaskExpander]]:
        tasks: dict[tuple[str, int], Task[AppT, object]] = {}
        expanders: dict[tuple[str, int], TaskExpander] = {}
        for definition in definitions:
            if isinstance(definition, Task):
                identity = definition.ref.id, definition.ref.revision
                if identity in tasks:
                    raise AIError(ErrorCode.BINDING_CONFLICT)
                tasks[identity] = definition
            elif isinstance(definition, TaskExpander):
                identity = definition.id, definition.revision
                if identity in expanders:
                    raise AIError(ErrorCode.BINDING_CONFLICT)
                expanders[identity] = definition
            else:
                raise TypeError("definitions must be Task or TaskExpander")
        return MappingProxyType(dict(sorted(tasks.items()))), MappingProxyType(dict(sorted(expanders.items())))

    def shares_execution_owner(self, other: TaskEngine[object]) -> bool:
        """Whether two definition views borrow the same task execution lifetime."""
        return self._owner is other._owner

    @property
    def authorization(self) -> AuthorizationPolicy:
        return self._authorization

    @property
    def inputs(self) -> InputCaptures:
        return self._input_captures

    @property
    def persistence(self) -> Persistence:
        return self._persistence

    @property
    def context(self) -> ExecutionContext[AppT]:
        return self._context

    @property
    def namespace(self) -> str:
        return self._persistence.namespace

    @property
    def tenant_id(self) -> str:
        return self._persistence.tenant_id

    @property
    def correlation(self) -> CorrelationData:
        return self._context.correlation

    def _ensure_open(self) -> None:
        if self._closed or self._owner._closed or self._owner._closing or not self._persistence.ready:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, retryable=False)

    def _resolve_principal(self, principal: Principal | None) -> Principal:
        selected = self._default_principal if principal is None else principal
        if selected.tenant_id != self.tenant_id:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        return selected

    def _require_task_node_runtime(self) -> TaskNodeExecutor[AppT]:
        return self._task_node_runtime

    async def _inspect_execution(self, execution_id: str, *, principal: Principal) -> ExecutionView:
        return await self._execution_reads.inspect(execution_id, principal=principal)

    async def _watch_execution_tree(self, execution_id: str, *, principal: Principal,
        after_event_seqs: Mapping[str, int] | None = None, include_content: bool = False,
        ready: asyncio.Event | None = None, include_output_preview: bool = False,
        include_descendants: bool = True,
    ) -> AsyncIterator[ExecutionTreeEvent]:
        watch = await self._execution_reads.tree_watcher(
            execution_id, principal=principal, local=self._tree_streamer.stream,
        )
        async with aclosing(watch(execution_id, principal=principal,
            after_event_seqs=after_event_seqs, include_content=include_content, ready=ready,
            include_output_preview=include_output_preview,
            include_descendants=include_descendants)) as stream:
            async for event in stream:
                yield event

    async def _capture_execution_tree(self, execution_id: str, *, principal: Principal,
        after_event_seqs: Mapping[str, int] | None = None, include_descendants: bool = True,
    ) -> tuple[tuple[ExecutionView, int, int], ...]:
        return await self._tree_streamer.capture(execution_id, principal=principal, after_event_seqs=after_event_seqs,
            include_descendants=include_descendants)

    def _replay_execution_tree(self, captured: tuple[tuple[ExecutionView, int, int], ...], *,
        principal: Principal, after_event_seqs: Mapping[str, int] | None = None, include_content: bool = False,
    ) -> AsyncIterator[ExecutionTreeEvent]:
        return self._tree_streamer.replay(captured, principal=principal,
            after_event_seqs=after_event_seqs, include_content=include_content)

    def _register_observation(self, session: ObservationSession) -> None:
        self._ensure_open()
        self._observation_sessions.add(session)

    def _release_observation(self, session: ObservationSession) -> None:
        self._observation_sessions.discard(session)

    async def wake_owned_graph(self, graph_id: str, *, tenant_id: str) -> bool:
        """Prompt an already-running scheduler to observe a committed graph change."""
        return await self._launcher.wake_owned_graph(graph_id, tenant_id=tenant_id)

    def add_close_callback(self, callback: Callable[[TaskEngine[AppT]], None]) -> None:
        """Notify an owner after successful cleanup; definition views share that lifetime.

        Callbacks run synchronously and are removed only after returning. A failed
        callback is retried by close without repeating successful resource cleanup.
        """
        owner = self._owner
        owner._close_callbacks.append(callback)
        if owner._closed:
            owner._notify_closed()

    def _notify_closed(self) -> None:
        if self._notifying_closed:
            return
        self._notifying_closed = True
        try:
            while self._close_callbacks:
                self._close_callbacks[0](self)
                self._close_callbacks.popleft()
            self._release_persistence()
        finally:
            self._notifying_closed = False

    def borrow_for_evaluation(self) -> Callable[[], None]:
        """Retain this definition view and its producer until Evaluation releases it."""
        self._ensure_open()
        token = object()
        owner = self._owner
        owner._evaluation_borrowers[token] = self

        def release() -> None:
            owner._evaluation_borrowers.pop(token, None)

        return release

    async def close(self) -> None:
        borrowers = self._owner._evaluation_borrowers
        if borrowers and (self._owner is self or any(view is self for view in borrowers.values())):
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY, "TaskEngine is borrowed by Evaluation")
        if self._owner is not self:
            self._closed = True
            return
        if self._closed:
            self._notify_closed()
        else:
            self._closing = True
            if self._close_task is None or (self._close_task.done() and (self._close_task.cancelled() or self._close_task.exception() is not None)):
                self._close_task = asyncio.create_task(self._cleanup(), name="linktools-task-engine-close")
            await asyncio.shield(self._close_task)
        # Keep ownership until physical close succeeds, including retry after
        # a context exit whose producer cleanup or persistence close failed.
        if self._owned_persistence is not None:
            await self._owned_persistence.close()
            self._owned_persistence = None

    async def _cleanup(self) -> None:
        sessions = tuple(self._observation_sessions)
        settlements = tuple(self._cancel_settlements)
        for session in sessions:
            session.stop()
        for settlement in settlements:
            settlement.stop()
        timeout = max(
            max((session.close_timeout for session in sessions), default=0.0),
            self._observation_close_timeout_seconds if settlements else 0.0,
        )
        deadline = asyncio.get_running_loop().time() + timeout
        for session in sessions:
            await session.close(deadline=deadline)
        for settlement in settlements:
            await settlement.close(deadline=deadline)
        await self._graph_service.drain_owned_finalizers()
        await self._graph_service.preflight_close()
        await self._launcher.shutdown()
        await self._graph_service.drain_metric_projector()
        await self._input_materializer.close()
        if self._metrics is not None:
            await self._metrics.close()
        self._closed = True
        self._notify_closed()

    @property
    def definitions(self) -> tuple[Task[AppT, object], ...]:
        return tuple(self._declarations.values())

    @property
    def expanders(self) -> tuple[TaskExpander, ...]:
        return tuple(self._expanders.values())

    def definition(self, ref: TaskRef[_ResultT]) -> Task[AppT, _ResultT]:
        try:
            return self._tasks[(ref.id, ref.revision)]
        except KeyError as error:
            raise AIError(ErrorCode.BINDING_NOT_REGISTERED) from error

    def expander_definition(self, ref: TaskExpanderRef) -> TaskExpander:
        try:
            return self._expanders[(ref.id, ref.revision)]
        except KeyError as error:
            raise AIError(ErrorCode.BINDING_NOT_REGISTERED) from error

    def with_definitions(self, *definitions: Task[AppT, object]) -> "TaskEngine[AppT]":
        self._ensure_open()
        tasks, expanders = self._definition_maps((*self._declarations.values(), *self._expanders.values(), *definitions))
        declarations = tasks
        tasks = MappingProxyType({key: self._bind_agent_task(value) for key, value in tasks.items()})
        view = copy(self)
        view._tasks, view._expanders = tasks, expanders
        view._declarations = declarations
        view._history = (TaskHistory(self._execution_service, self._agent_execution_ports)
                         if any(task.agent_execution is not None for task in declarations.values()) else None)
        view._owner = self._owner
        return view

    async def start(
        self,
        graph: TaskGraph,
        *,
        idempotency_key: str,
        principal: Principal | None = None,
        limits: TaskGraphLimits | None = None,
        budget: RunBudget | None = None,
        tool_effects: ToolEffects = "live",
        correlation: Mapping[str, object] | None = None,
    ) -> TaskGraphRun[AppT]:
        submission = await self.prepare_submission(
            graph, principal=principal, idempotency_key=idempotency_key,
            limits=limits, budget=budget, tool_effects=tool_effects, correlation=correlation,
        )
        result = await self.start_prepared(submission)
        if not result.admitted:
            raise AIError(
                ErrorCode.TASK_NOT_READY, "submission_cancelled",
                safe_details={"phase": "task_submission_start", "reason": "submission_cancelled"},
            )
        return TaskGraphRun(
            self, self._graph_service, graph.graph_id,
            submission.admission.principal, self._watch_execution_tree,
            _model_refresh_interval_seconds=self.model_refresh_interval_seconds,
            _stream_reconnect_attempts=self._stream_reconnect_attempts,
            _observation_close_timeout_seconds=self._observation_close_timeout_seconds,
        )

    async def prepare_submission(
        self,
        graph: TaskGraph,
        *,
        idempotency_key: str,
        principal: Principal | None = None,
        limits: TaskGraphLimits | None = None,
        budget: RunBudget | None = None,
        tool_effects: ToolEffects = "live",
        correlation: Mapping[str, object] | None = None,
    ) -> TaskGraphSubmission:
        return await self._prepare_submission(graph, idempotency_key=idempotency_key,
            principal=principal, limits=limits, budget=budget, tool_effects=tool_effects, correlation=correlation, describe=False)

    async def describe_submission(
        self,
        graph: TaskGraph,
        *,
        idempotency_key: str,
        principal: Principal | None = None,
        limits: TaskGraphLimits | None = None,
        budget: RunBudget | None = None,
        tool_effects: ToolEffects = "live",
        correlation: Mapping[str, object] | None = None,
    ) -> TaskGraphSubmission:
        """Resolve submission identity without storing input or launching work."""
        return await self._prepare_submission(graph, idempotency_key=idempotency_key,
            principal=principal, limits=limits, budget=budget, tool_effects=tool_effects, correlation=correlation, describe=True)

    async def _prepare_submission(
        self,
        graph: TaskGraph,
        *,
        idempotency_key: str,
        principal: Principal | None = None,
        limits: TaskGraphLimits | None = None,
        budget: RunBudget | None = None,
        tool_effects: ToolEffects = "live",
        correlation: Mapping[str, object] | None = None,
        describe: bool,
    ) -> TaskGraphSubmission:
        runtime = self
        request = await runtime._admit_graph(
            graph, principal=principal, idempotency_key=idempotency_key,
            limits=limits, budget=budget, tool_effects=tool_effects, correlation=correlation,
        )
        task_runtime = runtime._require_task_node_runtime()
        activation = await task_runtime.activate_graph(
            graph, tuple(self._tasks.values()), tuple(self._expanders.values()),
            track_pre_admission=True,
        )
        assert activation is not None
        failure: BaseException | None = None
        try:
            if describe:
                return await self._graph_service.describe_submission(request)
            return await self._graph_service.prepare_submission(request)
        except BaseException as error:
            failure = error
            raise
        finally:
            await task_runtime.finish_graph_activation(
                graph.graph_id, request.principal.tenant_id, activation,
                admitted=False, failure=failure,
            )

    async def prepare_described_submission(
        self, submission: TaskGraphSubmission,
    ) -> bool:
        runtime = self
        runtime._ensure_open()
        task_runtime = runtime._require_task_node_runtime()
        activation = await task_runtime.activate_graph(
            submission.graph, tuple(self._tasks.values()),
            tuple(self._expanders.values()), track_pre_admission=True,
        )
        assert activation is not None
        failure: BaseException | None = None
        try:
            _, created = await self._graph_service.prepare_described_with_disposition(submission)
            return created
        except BaseException as error:
            failure = error
            raise
        finally:
            await task_runtime.finish_graph_activation(
                submission.graph.graph_id, submission.ref.tenant_id,
                activation, admitted=False, failure=failure,
            )

    async def start_prepared(
        self, submission: TaskGraphSubmission,
    ) -> TaskSubmissionResult:
        runtime = self
        runtime._ensure_open()
        task_runtime = runtime._require_task_node_runtime()
        activation = await task_runtime.activate_graph(
            submission.graph, tuple(self._tasks.values()),
            tuple(self._expanders.values()), track_pre_admission=True,
        )
        assert activation is not None
        admitted = False
        failure: BaseException | None = None
        try:
            submission = await self._graph_service.prepare_described(submission)
            try:
                result = await self._graph_service.start_prepared(submission)
            except AIError as error:
                admitted = error.safe_details.get("durable_admitted") is True
                raise
            admitted = result.admitted
            return result
        except BaseException as error:
            failure = error
            raise
        finally:
            await task_runtime.finish_graph_activation(
                submission.graph.graph_id, submission.ref.tenant_id,
                activation, admitted=admitted, failure=failure,
            )

    async def cancel_submission(
        self,
        submission: TaskSubmissionRef,
        *,
        principal: Principal | None = None,
        idempotency_key: str,
    ) -> TaskSubmissionCancellation:
        self._ensure_open()
        return await self._graph_service.cancel_submission(
            submission, principal=self._resolve_principal(principal),
            idempotency_key=idempotency_key,
        )

    async def inspect(
        self,
        graph_id: str,
        *,
        principal: Principal | None = None,
        require_existing: bool = False,
    ) -> TaskGraphInspection | None:
        """Inspect a graph without opening a run or activating its tasks.

        By default, an absent graph returns None after authorization. With
        require_existing, absence is denied before calling the policy, like get().
        """
        self._ensure_open()
        return await self._graph_service.inspect_state(
            graph_id, principal=self._resolve_principal(principal), require_existing=require_existing,
        )

    async def inspect_published(
        self,
        graph_id: str,
        *,
        principal: Principal | None = None,
    ) -> TaskGraphInspection | None:
        """Inspect an authorized published graph, or return None before publication."""
        self._ensure_open()
        return await self._graph_service.inspect_published_state(
            graph_id, principal=self._resolve_principal(principal),
        )

    async def read_graph_state(
        self, graph_id: str, *, principal: Principal | None = None,
    ) -> TaskGraphState:
        """Read the complete authorized graph without opening a run handle."""
        self._ensure_open()
        state = await self._graph_service.state(graph_id, principal=self._resolve_principal(principal))
        self._bind_graph_history(state)
        return state

    async def get(
        self,
        graph_id: str,
        *,
        principal: Principal | None = None,
    ) -> TaskGraphRun[AppT]:
        runtime = self
        runtime._ensure_open()
        resolved_principal = runtime._resolve_principal(principal)
        await self._graph_service.inspect(graph_id, principal=resolved_principal)
        return TaskGraphRun(
            runtime,
            self._graph_service,
            graph_id,
            resolved_principal,
            runtime._watch_execution_tree,
            _model_refresh_interval_seconds=self.model_refresh_interval_seconds,
            _stream_reconnect_attempts=self._stream_reconnect_attempts,
            _observation_close_timeout_seconds=self._observation_close_timeout_seconds,
        )

    async def recover_pending(
        self,
        *,
        cursor: str | None = None,
        limit: int = 100,
        principal: Principal | None = None,
    ) -> Page[TaskGraphResult]:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 1000
            or cursor is not None
            and (not isinstance(cursor, str) or not cursor)
        ):
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID)
        return await self._recover_pending_tasks(
            self,
            cursor=cursor,
            limit=limit,
            principal=principal,
        )

    async def _activate_graph(
        self,
        graph_id: str,
        principal: Principal,
        *,
        recovery_nodes: tuple[TaskNodeInfo, ...] | None = None,
        recovery_principal: Principal | None = None,
    ) -> None:
        runtime = self
        runtime._ensure_open()
        admissions = runtime._task_admissions
        if admissions is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        authorization_principal = (
            principal if recovery_principal is None else recovery_principal
        )
        nodes = recovery_nodes
        if nodes is None:
            nodes = await self._graph_service.recovery_nodes(
                graph_id,
                principal=authorization_principal,
            )
        admission = await admissions.get(
            graph_id,
            tenant_id=principal.tenant_id,
        )
        if (
            admission is None
            or admission.graph_id != graph_id
            or admission.principal.tenant_id != principal.tenant_id
        ):
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_activate_graph", "reason": "graph_activation_admission_identity_mismatch"},
            )
        task_runtime = runtime._require_task_node_runtime()
        graph = TaskGraph(
            graph_id,
            tuple(
                TaskNode.from_resolved(
                    node.node_id,
                    node.dependencies,
                    task=node.task,
                    budget_cost=node.budget_cost,
                    expander=node.expander,
                    input_refs=node.input_refs,
                    input_capture=node.input_capture,
                    timeout_seconds=node.timeout_seconds,
                    max_attempts=node.max_attempts,
                    retry_delay_seconds=node.retry_delay_seconds,
                    output_contract=node.output_contract,
                    effect_policy=node.effect_policy,
                    reconcile=node.reconcile,
                    dependency_policy=node.dependency_policy,
                    failure_policy=node.failure_policy,
                )
                for node in nodes
            ),
        )
        await task_runtime.activate_graph(
            graph,
            tuple(self._tasks.values()),
            tuple(self._expanders.values()),
        )


    async def _task_execution(
        self,
        graph_id: str,
        node_id: str,
        execution_id: str,
        principal: Principal,
    ) -> Execution[AppT]:
        self._ensure_open()
        port = await self._agent_port_for_node(graph_id, node_id, principal)
        async def cancel(idempotency_key: str | None, force: bool) -> CancelExecutionResult:
            return await self._cancel_task_execution(
                graph_id, node_id, execution_id, principal, idempotency_key, force,
            )

        if port is not None:
            return await port.get(execution_id, principal, cancel=cancel)
        return Execution(
            self._execution_binding, execution_id, principal, self._watch_execution_tree,
            None, cancel,
        )


    def _bind_graph_history(self, state: TaskGraphState) -> None:
        nodes = {node.node_id: node for node in state.nodes}
        for node_state in state.node_states:
            node = nodes[node_state.node_id]
            if node_state.execution_id is None or node.task is None:
                continue
            definition = self._declarations.get((node.task.id, node.task.revision))
            if definition is not None and definition.agent_execution is not None:
                self._agent_execution_ports[node_state.execution_id] = definition.agent_execution

    async def _agent_port_for_node(self, graph_id: str, node_id: str, principal: Principal) -> "AgentExecutionPort[AppT] | None":
        state = await self._graph_service.state(graph_id, principal=principal)
        node = next((node for node in state.nodes if node.node_id == node_id), None)
        if node is None or node.task is None:
            return None
        definition = self._declarations.get((node.task.id, node.task.revision))
        if definition is None:
            raise AIError(ErrorCode.BINDING_NOT_REGISTERED)
        return definition.agent_execution

    async def _cancel_task_execution(
        self,
        graph_id: str,
        node_id: str,
        execution_id: str,
        principal: Principal,
        idempotency_key: str | None,
        force: bool,
    ) -> CancelExecutionResult:
        self._ensure_open()
        key = secrets.token_urlsafe(32) if idempotency_key is None else idempotency_key
        request = CancelGraphRequest(principal, key, force)
        view = await self._inspect_execution(
            execution_id,
            principal=principal,
        )
        if view.binding_kind == "task":
            await self._graph_service.settle_execution_cancellation(
                graph_id,
                node_id,
                execution_id,
                request,
                cancel_confirmed=None,
            )
        try:
            if view.binding_kind == "task":
                cancelled = await self._execution_service.cancel_task(
                    execution_id,
                    principal=principal,
                )
            else:
                port = await self._agent_port_for_node(graph_id, node_id, principal)
                if port is None:
                    raise AIError(ErrorCode.BINDING_NOT_REGISTERED)
                cancelled = await port.cancel(
                    execution_id,
                    CancelExecutionRequest(
                        principal,
                        key,
                        force,
                    ),
                )
        except AIError as error:
            if error.code is ErrorCode.TASK_EFFECT_UNKNOWN:
                await self._graph_service.settle_execution_cancellation(
                    graph_id,
                    node_id,
                    execution_id,
                    request,
                    cancel_confirmed=None,
                )
            raise

        if cancelled.cancelled:
            await self._graph_service.settle_execution_cancellation(
                graph_id,
                node_id,
                execution_id,
                request,
                cancel_confirmed=True,
            )
        else:
            await self._graph_service.settle_execution_cancellation(
                graph_id,
                node_id,
                execution_id,
                request,
                cancel_confirmed=False,
            )
        return cancelled


    async def _admit_graph(
        self,
        graph: TaskGraph,
        *,
        principal: "Principal | None",
        idempotency_key: str,
        limits: "TaskGraphLimits | None",
        budget: RunBudget | None = None,
        tool_effects: ToolEffects = "live",
        correlation: "Mapping[str, object] | None" = None,
    ) -> TaskGraphRequest:
        self._ensure_open()
        resolved_principal = self._resolve_principal(principal)
        effective_correlation = overlay_correlation(
            self.correlation,
            correlation,
        )
        selected_limits = limits or TaskGraphLimits()
        validate_idempotency_key(idempotency_key)
        graph.validate_limits(selected_limits)
        _logger.info(
            "task graph request prepared: graph=%s tenant=%s nodes=%s",
            graph.graph_id,
            resolved_principal.tenant_id,
            len(graph.nodes),
        )
        return TaskGraphRequest(
            graph,
            resolved_principal,
            idempotency_key,
            selected_limits,
            effective_correlation,
            budget,
            tool_effects,
        )


    async def _recover_pending_tasks(
        self,
        engine: TaskEngine[AppT],
        *,
        cursor: str | None,
        limit: int,
        principal: Principal | None,
    ) -> Page[TaskGraphResult]:
        self._ensure_open()
        admissions = self._task_admissions
        if admissions is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        resolved_principal = self._resolve_principal(principal)
        if resolved_principal.tenant_id != self.tenant_id:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)
        page = await admissions.list_recoverable_page(
            cursor=cursor,
            limit=limit,
        )
        launches = tuple(page.items)
        for launch in launches:
            if launch.principal.tenant_id != resolved_principal.tenant_id:
                raise AIError(
                    ErrorCode.STORAGE_INTEGRITY_ERROR,
                    safe_details={"phase": "graph_recover_pending_tasks", "reason": "pending_graph_launch_tenant_mismatch"},
                )
            recovery_nodes = await self._graph_service.recovery_nodes(
                launch.graph_id,
                principal=resolved_principal,
            )
            await engine._activate_graph(
                launch.graph_id,
                launch.principal,
                recovery_nodes=recovery_nodes,
                recovery_principal=resolved_principal,
            )
        recovered: list[TaskGraphResult] = []
        for launch in launches:
            idempotency_key = "recover-pending-" + canonical_sha256(
                {
                    "namespace": self.namespace,
                    "principal": principal_identity_payload(resolved_principal),
                    "graph_id": launch.graph_id,
                }
            )
            recovered.append(
                await self._graph_service.recover(
                    launch.graph_id,
                    RecoverGraphRequest(resolved_principal, idempotency_key),
                )
            )
        return Page(tuple(recovered), page.next_cursor)


    async def budget_usage(
        self, graph_id: str, *, principal: Principal | None = None,
    ) -> BudgetUsage | None:
        self._ensure_open()
        resolved = self._resolve_principal(principal)
        await self._graph_service.inspect(graph_id, principal=resolved)
        admissions = self._task_admissions
        if admissions is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        admission = await admissions.get(graph_id, tenant_id=resolved.tenant_id)
        if admission is None:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_budget_usage", "reason": "graph_admission_missing"},
            )
        if admission.budget_scope_id is None:
            return None
        budgets = self._budgets
        if budgets is None:
            raise AIError(ErrorCode.RUNTIME_DEPENDENCY_NOT_READY)
        usage = await budgets.read(admission.budget_scope_id)
        if usage.limits != admission.budget:
            raise AIError(
                ErrorCode.STORAGE_INTEGRITY_ERROR,
                safe_details={"phase": "graph_budget_usage", "reason": "graph_budget_limits_mismatch"},
            )
        return usage


__all__ = ["TaskEngine"]
