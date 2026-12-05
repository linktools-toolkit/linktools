#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Runtime-scoped bounded metric dimension regressions."""
from ._runtime_test_helpers import model_features
from linktools.ai.model import create_model_binding

from ._runtime_test_helpers import workspace_features

from datetime import datetime, timedelta, timezone

import pytest
from linktools.ai.persistence import Persistence
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.errors import AIError, ErrorCode

from linktools.ai.observe import (
    MetricAggregation,
    MetricDefinition,
    MetricQuery,
    MetricSource,
    MetricType,
    MetricWindow,
    Metrics,
    Observation,
)
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.core import ExecutionContext
from linktools.ai.observe.service import MetricsService
from linktools.ai.workspace import Workspace


def test_runtime_context_normalizes_and_preserves_metric_dimensions() -> None:
    context = ExecutionContext(None, correlation={'request': 'root'}, metric_dimensions={'environment': 'prod', 'region': 'us-west'})

    assert dict(context.metric_dimensions) == {
        "environment": "prod",
        "region": "us-west",
    }
    overlaid = context.overlay({"request": "child"})
    assert dict(overlaid.correlation) == {"request": "child"}
    assert dict(overlaid.metric_dimensions) == dict(context.metric_dimensions)


@pytest.mark.parametrize(
    "dimensions",
    [
        {"execution_id": "execution"},
        {"linktools.owner": "value"},
        {"context.environment": "prod"},
        {f"key{index}": "value" for index in range(9)},
    ],
)
def test_runtime_context_rejects_unbounded_or_reserved_metric_dimensions(
    dimensions: dict[str, str],
) -> None:
    with pytest.raises(ValueError):
        ExecutionContext(None, metric_dimensions=dimensions)


@pytest.mark.asyncio
async def test_runtime_metric_dimensions_flow_into_automatic_observations_and_queries(
    tmp_path,
) -> None:
    workspace = Workspace.load(tmp_path)
    metrics = Metrics.in_memory(namespace="runtime-context")
    models = create_model_binding(api='openai', model="gpt-test")
    context = ExecutionContext(
        None,
        metric_dimensions={"environment": "prod", "region": "us-west"},
    )
    occurred_at = datetime.now(timezone.utc)
    observation = Observation(
        version=1,
        observation_id="runtime-context-observation",
        kind="linktools.model.request",
        occurred_at=occurred_at,
        source_namespace="default",
        tenant_id="default",
        status="SUCCEEDED",
        error_code=None,
        correlation={},
        dimensions={"agent_id": "default"},
        measurements=(),
    )

    features = workspace_features("workspace", workspace=workspace)
    async with Persistence.open('default', storage=PersistenceStorage.in_memory(), tenant_id='tenant') as persistence_93, Runtime.open(persistence=persistence_93, metrics=metrics, context=context, features=model_features(models, features)) as runtime:
        control = runtime._agent_lifecycle.metric_buffer  # type: ignore[attr-defined]
        assert isinstance(control, MetricsService)
        assert await control.try_record(observation) is True
        flushed = await runtime.metrics.flush()
        assert flushed.completed is True
        assert len(flushed.status.recorders) == 1
        assert flushed.status.accepted == flushed.status.recorders[0].accepted
        assert flushed.status.persisted == flushed.status.recorders[0].persisted
        assert flushed.status.pending == flushed.status.recorders[0].pending

    stored = await metrics.get_observation(observation.observation_id)
    assert stored is not None
    assert stored.source_namespace == "default"
    assert dict(stored.dimensions) == {
        "context.environment": "prod",
        "context.region": "us-west",
        "agent_id": "default",
    }

    result = await metrics.query(
        MetricQuery(
            "linktools.model.request.count",
            MetricWindow.between(
                occurred_at - timedelta(seconds=1),
                occurred_at + timedelta(seconds=1),
            ),
            filters={"context.environment": "prod"},
            group_by=("context.region",),
        )
    )
    assert len(result.points) == 1
    assert result.points[0].dimensions == (("context.region", "us-west"),)
    assert result.points[0].value == 1


@pytest.mark.asyncio
async def test_custom_metric_does_not_gain_implicit_context_query_fields() -> None:
    metrics = Metrics.in_memory(namespace="custom-context")
    await metrics.define(
        MetricDefinition(
            name="app.request.count",
            revision=1,
            observation_kind="app.request",
            source=MetricSource.observation_count(),
            metric_type=MetricType.COUNTER,
            unit="1",
            default_aggregation=MetricAggregation.SUM,
        )
    )

    with pytest.raises(AIError) as raised:
        await metrics.query(
            MetricQuery(
                "app.request.count",
                MetricWindow.recent(minutes=1),
                filters={"context.environment": "prod"},
            )
        )
    assert raised.value.code is ErrorCode.REQUEST_FIELD_INVALID


@pytest.mark.asyncio
async def test_runtime_recorder_reports_later_source_failure_after_enrichment_failure() -> None:
    from linktools.ai.observe._memory import InMemoryMetricStore

    class FailingStore(InMemoryMetricStore):
        async def put_observations(
            self, namespace: str, observations: tuple[Observation, ...],
        ) -> None:
            raise OSError("source unavailable")

    recorder = MetricsService(Metrics.from_store(FailingStore()))
    assert not await recorder.try_record(object())  # type: ignore[arg-type]
    assert recorder.status().last_failure_code == "ENRICHMENT_FAILED"
    observation = Observation(
        version=1, observation_id="later-source-error", kind="test.metric",
        occurred_at=datetime.now(timezone.utc), source_namespace="default",
        tenant_id="default", status="SUCCEEDED", error_code=None,
        correlation={}, dimensions={}, measurements=(),
    )
    assert not await recorder.try_record(observation)
    assert recorder.status().last_failure_code == "WRITE_FAILED"
    assert recorder.status().rejected == 1
    await recorder.close()


@pytest.mark.asyncio
async def test_runtimes_sharing_metrics_close_only_their_own_write_scopes() -> None:

    metrics = Metrics.in_memory()
    features = RuntimeFeatures("shared-metrics").borrow()
    async with Persistence.open('first', storage=PersistenceStorage.in_memory()) as persistence_187, Runtime.open(persistence=persistence_187, metrics=metrics, features=features) as first:
        async with Persistence.open('second', storage=PersistenceStorage.in_memory()) as persistence_190, Runtime.open(persistence=persistence_190, metrics=metrics, features=features) as second:
            observation = Observation(
                version=1, observation_id="second-pending", kind="test.metric",
                occurred_at=datetime.now(timezone.utc), source_namespace="second",
                tenant_id="default", status="SUCCEEDED", error_code=None,
                correlation={}, dimensions={}, measurements=(),
            )
            assert await second._agent_lifecycle.metric_buffer.try_record(observation)
            await first.close()
            assert second.metrics.status().accepting
            assert second.metrics.status().pending == 0
            assert await metrics.get_observation("second-pending") is not None
            assert (await second.metrics.flush()).completed
    assert await metrics.get_observation("second-pending") is not None


@pytest.mark.asyncio
async def test_runtime_cancelled_close_keeps_storage_open_until_metric_sink_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from linktools.ai.observe._memory import InMemoryMetricStore

    entered, release, returned, storage_closed = (asyncio.Event() for _ in range(4))

    class BlockingStore(InMemoryMetricStore):
        async def put_observations(
            self, namespace: str, observations: tuple[Observation, ...],
        ) -> None:
            entered.set()
            await release.wait()
            await super().put_observations(namespace, observations)
            returned.set()

    metrics = Metrics.from_store(BlockingStore())
    original_close = Persistence._run_close_actions

    async def close_storage(owner) -> None:
        assert returned.is_set()
        storage_closed.set()
        await original_close(owner)

    monkeypatch.setattr(Persistence, "_run_close_actions", close_storage)
    async with Runtime.open(
        "close-owner", storage=PersistenceStorage.in_memory(), metrics=metrics,
        features=RuntimeFeatures("close-metrics"),
    ) as runtime:
        observation = Observation(
            version=1, observation_id="close-inflight", kind="test.metric",
            occurred_at=datetime.now(timezone.utc), source_namespace="close-owner",
            tenant_id="default", status="SUCCEEDED", error_code=None,
            correlation={}, dimensions={}, measurements=(),
        )
        writing = asyncio.create_task(runtime._agent_lifecycle.metric_buffer.try_record(observation))
        await asyncio.wait_for(entered.wait(), 1)
        closing = asyncio.create_task(runtime.close())
        try:
            await asyncio.sleep(0)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            assert not writing.done()
            assert not returned.is_set()
            assert not storage_closed.is_set()
            assert runtime.metrics.status().persisted == 0
        finally:
            release.set()
            assert await asyncio.wait_for(writing, 1)
            await asyncio.wait_for(runtime.close(), 1)
    assert storage_closed.is_set()
    assert runtime.metrics.status().persisted == 1
    assert runtime.metrics.status().pending == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_cleanup", (False, True))
async def test_owned_metric_close_interrupts_slow_write_but_waits_for_real_exit(
    monkeypatch: pytest.MonkeyPatch, slow_cleanup: bool,
) -> None:
    import asyncio

    from linktools.ai.observe import service as metrics_service
    from linktools.ai.observe._memory import InMemoryMetricStore

    entered, stopped, release, storage_closed = (asyncio.Event() for _ in range(4))

    class BlockingStore(InMemoryMetricStore):
        async def put_observations(self, namespace, observations):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
                if slow_cleanup:
                    await release.wait()

    monkeypatch.setattr(metrics_service, "_CLOSE_GRACE_SECONDS", 0.02)
    original_close = Persistence._run_close_actions

    async def close_storage(owner) -> None:
        assert stopped.is_set()
        if slow_cleanup:
            assert release.is_set()
        storage_closed.set()
        await original_close(owner)

    monkeypatch.setattr(Persistence, "_run_close_actions", close_storage)
    async with Runtime.open(
        "scheduled-close-owner", storage=PersistenceStorage.in_memory(),
        metrics=Metrics.from_store(BlockingStore()), features=RuntimeFeatures("scheduled-close"),
    ) as runtime:
        runtime._agent_lifecycle.metric_buffer.schedule(Observation(
            version=1, observation_id="close-inflight", kind="test.metric",
            occurred_at=datetime.now(timezone.utc), source_namespace="scheduled-close-owner",
            tenant_id="default", status="SUCCEEDED", error_code=None,
            correlation={}, dimensions={}, measurements=(),
        ))
        await asyncio.wait_for(entered.wait(), 1)
        close = asyncio.create_task(runtime.close())
        try:
            await asyncio.wait_for(stopped.wait(), 1)
            if slow_cleanup:
                assert not close.done()
                assert not storage_closed.is_set()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.shield(close), 1)
    assert storage_closed.is_set()
    assert runtime.metrics.status().pending == 0
    assert runtime.metrics.status().unconfirmed == 1


@pytest.mark.asyncio
async def test_metrics_resources_do_not_enter_captured_agent_binding_identity() -> None:
    from linktools.ai.agent import AgentCompiler

    features = RuntimeFeatures("metric-resource-identity")
    features.agent("default")
    models = create_model_binding(api="openai", model="unused-offline-model")
    features.model("default", models)
    capture = await features.resolve()
    bindings = []
    for metrics in (None, Metrics.in_memory(), Metrics.in_memory()):
        async with Persistence.open('metric-resource-identity', storage=PersistenceStorage.in_memory()) as persistence_290, Runtime.open(persistence=persistence_290, features=features.borrow(), metrics=metrics) as runtime:
            compiled = runtime.agents.get().derive(instructions=("fixed binding",)).compiled
            assert compiled is not None
            compiler = AgentCompiler(
                models=capture.models, candidates=(),
                agents={compiled.spec.id: compiled.spec},
            )
            bindings.append(compiler.bind(compiled).binding_contract.to_payload())
            assert runtime.metrics.status().enabled is (metrics is not None)
    assert bindings[0] == bindings[1] == bindings[2]
