#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use Task, Evaluation and metrics together from their public composition entry points."""

import asyncio
from pathlib import Path

import pytest

from linktools.ai.core import TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.evaluation import (
    CandidateSpec, CaseRef, CaseSpec, DatasetRef, DatasetSpec, EvaluationSpec,
    StartEvaluationRequest,
)
from linktools.ai.evaluation.engine import Evaluations
from linktools.ai.observe import Metrics, Observation
from linktools.ai.observe._memory import InMemoryMetricStore
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime
from linktools.ai.task import Task, TaskGraph, TaskNode, TaskNodeContext
from linktools.ai.task.engine import TaskEngine

from .test_evaluation_consumers import PRINCIPAL, echo, exact, rule_scorer


@pytest.mark.asyncio
async def test_task_only_runtime_settles_graph_and_closes_owned_scopes_with_metrics_isolated(
    tmp_path: Path,
) -> None:
    metric_entered, release_metrics, node_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class SlowMetricStore(InMemoryMetricStore):
        async def put_observations(
            self, namespace: str, observations: tuple[Observation, ...],
        ) -> None:
            metric_entered.set()
            await release_metrics.wait()
            await super().put_observations(namespace, observations)

    async def wait_for_cancel(context: TaskNodeContext[None]) -> None:
        node_entered.set()
        await asyncio.Future()

    metrics = Metrics.from_store(SlowMetricStore())
    target = Task("echo", echo, effect_policy="none")
    scorer = Task("scorer", exact, effect_policy="none")
    blocking = Task("blocking", wait_for_cancel, effect_policy="none")
    async with Persistence.open(
        "composed-metrics", storage=PersistenceStorage.sqlite(tmp_path / "domains.sqlite"),
        tenant_id=PRINCIPAL.tenant_id,
    ) as persistence, TaskEngine.open(
        target, persistence=persistence, metrics=metrics,
    ) as external, Runtime.open(persistence=persistence, metrics=metrics) as runtime:
        engine = await runtime.tasks.create(target, scorer, blocking)
        evaluations = await runtime.evaluations.create(engine)
        external_evaluations = await runtime.evaluations.create(external)
        try:
            dataset = await evaluations.publish_dataset(
                DatasetSpec(DatasetRef("samples", 1), cases=(
                    CaseSpec.task(CaseRef("samples", "sample", 1),
                                  input={"answer": "yes"}, expected="yes"),
                )),
                principal=PRINCIPAL, idempotency_key="publish",
            )
            evaluation = await evaluations.start(StartEvaluationRequest(
                EvaluationSpec(dataset, (CandidateSpec("candidate", task=target.ref),),
                               (rule_scorer(scorer),)),
                PRINCIPAL, "evaluate",
            ))
            assert (await evaluation.wait(timeout_seconds=10)).result.completion == "complete"
            assert (await evaluation.create_report()).scores[0].mean == 1.0
            await asyncio.wait_for(metric_entered.wait(), 5)
            assert not (await runtime.metrics.flush(timeout_seconds=0)).completed

            graph = await engine.start(
                TaskGraph("cancel-while-recording", (TaskNode("blocking", task=blocking),)),
                principal=PRINCIPAL, idempotency_key="start-blocking",
            )
            await asyncio.wait_for(node_entered.wait(), 5)
            result = await graph.cancel(idempotency_key="cancel", settle_timeout_seconds=2)
            assert result.status is TaskStatus.CANCELLED
            assert (await graph.state()).status is TaskStatus.CANCELLED
            assert not release_metrics.is_set()
        finally:
            release_metrics.set()

        flush = await runtime.metrics.flush()
        assert flush.completed
        assert flush.status.recorders == (engine.metrics.status(),)
        assert flush.status.persisted > 0
        await runtime.close()
        assert evaluations.closed and external_evaluations.closed
        with pytest.raises(AIError) as closed:
            await engine.get(graph.graph_id, principal=PRINCIPAL)
        assert closed.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY

        # The evaluation bound through Runtime borrowed the peer Task producer.
        assert persistence.ready and external.metrics.status().accepting
        peer = await external.start(
            TaskGraph("peer", (TaskNode("echo", task=target, input={"answer": "peer"}),)),
            principal=PRINCIPAL, idempotency_key="start-peer",
        )
        assert (await peer.wait(timeout_seconds=10)).result.status is TaskStatus.SUCCEEDED
        assert await peer.result("echo") == "peer"


@pytest.mark.asyncio
async def test_settled_evaluation_close_error_survives_task_close_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with Runtime.open("composed-retry", storage=PersistenceStorage.in_memory()) as runtime:
        engine = await runtime.tasks.create()
        evaluations = await runtime.evaluations.create(engine)
        close_evaluations = evaluations.close
        cleanup_error = ValueError("evaluation cleanup reported a terminal failure")

        async def close_with_terminal_error() -> None:
            await close_evaluations()
            raise cleanup_error

        # A fully drained scope can report a terminal error separately from
        # releasing its TaskEngine borrow. An independent borrower still has
        # the right to prevent its engine from being torn down prematurely.
        monkeypatch.setattr(evaluations, "close", close_with_terminal_error)
        async with Evaluations.open(engine):
            with pytest.raises(AIError) as blocked:
                await runtime.close()
            assert blocked.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
            assert evaluations.closed and engine.persistence.ready

        with pytest.raises(ValueError) as settled:
            await runtime.close()
        assert settled.value is cleanup_error
        assert not engine.persistence.ready
