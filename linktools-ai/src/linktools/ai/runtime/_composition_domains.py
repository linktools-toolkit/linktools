#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""On-demand composition of Task and Evaluation producers."""

from asyncio import Lock
from builtins import ExceptionGroup
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Generic, TypeVar

from ..core.defaults import DEFAULTS

if TYPE_CHECKING:
    from ..asset import AssetStoreReader
    from ..core import AuthorizationPolicy, ExecutionContext, JsonValue
    from ..evaluation.engine import Evaluations
    from ..observe import MetricRecorderProvider, MetricsControl
    from ..persistence import Persistence
    from ..task import Task, TaskExpander
    from ..task.engine import TaskEngine

AppT = TypeVar("AppT")


class RuntimeTasks(Generic[AppT]):
    """Own the engines bound in one composition, not independently opened engines."""

    def __init__(
        self, *, persistence: "Persistence", context: "ExecutionContext[AppT]",
        authorization: "AuthorizationPolicy", metrics: "MetricRecorderProvider | None",
        lifecycle_lock: Lock, ensure_open: Callable[[], None],
    ) -> None:
        self._persistence = persistence
        self._context = context
        self._authorization = authorization
        self._metrics = metrics
        self._lifecycle_lock = lifecycle_lock
        self._ensure_open = ensure_open
        self._asset_sources: Mapping[str, AssetStoreReader] | None = None
        self._defaults: Mapping[str, JsonValue] = {}
        self._observation_close_timeout_seconds = DEFAULTS["stream"]["close_timeout_seconds"]
        self._engines: dict[TaskEngine[AppT], None] = {}

    def _configure(
        self, *, asset_sources: "Mapping[str, AssetStoreReader]", defaults: "Mapping[str, JsonValue]",
        observation_close_timeout_seconds: float,
    ) -> None:
        self._asset_sources = dict(asset_sources)
        self._defaults = defaults
        self._observation_close_timeout_seconds = observation_close_timeout_seconds

    async def bind(self, *definitions: "Task[AppT, object] | TaskExpander") -> "TaskEngine[AppT]":
        """Create one owned engine; reuse it or its definition views for later starts."""
        from ..task.engine import TaskEngine

        async with self._lifecycle_lock:
            self._ensure_open()
            defaults = self._defaults.get("task", {})
            assert isinstance(defaults, dict)
            engine = TaskEngine(
                *definitions, persistence=self._persistence, context=self._context,
                authorization=self._authorization, metrics=self._metrics,
                asset_sources=self._asset_sources,
                observation_close_timeout_seconds=self._observation_close_timeout_seconds,
                model_refresh_interval_seconds=defaults.get(
                    "model_refresh_interval_seconds", DEFAULTS["task"]["model_refresh_interval_seconds"],
                ),
                stream_reconnect_attempts=defaults.get(
                    "stream_reconnect_attempts", DEFAULTS["task"]["stream_reconnect_attempts"],
                ),
            )
            self._engines[engine] = None
            engine.add_close_callback(self._release)
            return engine

    def _release(self, engine: "TaskEngine[AppT]") -> None:
        self._engines.pop(engine, None)

    async def _wake(self, graph_id: str, tenant_id: str) -> None:
        for engine in tuple(self._engines):
            if await engine.wake_owned_graph(graph_id, tenant_id=tenant_id):
                return

    def _metric_controls(self) -> "tuple[MetricsControl, ...]":
        return tuple(engine.metrics for engine in self._engines)

    async def _close(self) -> None:
        for engine in reversed(tuple(self._engines)):
            await engine.close()


class RuntimeEvaluations(Generic[AppT]):
    """Own bound evaluations while borrowing their engines."""

    def __init__(self, *, lifecycle_lock: Lock, ensure_open: Callable[[], None]) -> None:
        self._lifecycle_lock = lifecycle_lock
        self._ensure_open = ensure_open
        self._evaluations: dict[Evaluations, None] = {}
        self._settled_errors: list[Exception] = []

    async def bind(
        self, engine: "TaskEngine[AppT]", *, assets: Sequence["AssetStoreReader"] = (),
    ) -> "Evaluations":
        """Borrow the given engine and close the evaluation before its dependencies."""
        from ..evaluation.engine import Evaluations

        async with self._lifecycle_lock:
            self._ensure_open()
            evaluation = await Evaluations.create(engine, assets=assets)
            self._evaluations[evaluation] = None
            evaluation.add_close_callback(self._release)
            return evaluation

    def _release(self, evaluation: "Evaluations") -> None:
        self._evaluations.pop(evaluation, None)

    def _preflight_handoff(self) -> None:
        for evaluation in self._evaluations:
            evaluation.preflight_handoff()

    def _stop_admission(self) -> None:
        for evaluation in self._evaluations:
            evaluation.stop_admission()

    async def _close(self) -> None:
        for evaluation in reversed(tuple(self._evaluations)):
            try:
                await evaluation.close()
            except Exception as error:
                if not evaluation.closed:
                    raise
                # A settled producer error must not prevent releasing its dependencies.
                self._settled_errors.append(error)

    def _report_close_errors(self) -> None:
        errors, self._settled_errors = self._settled_errors, []
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Evaluation cleanup failed", errors)


__all__ = ["RuntimeTasks", "RuntimeEvaluations"]
