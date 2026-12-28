#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Selected usage and derived evaluation lifetimes follow retained sources."""

from linktools.ai.persistence import Persistence
from linktools.ai.task.engine import TaskEngine
from linktools.ai.evaluation.engine import Evaluations
from ._runtime_test_helpers import model_features

import asyncio
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from linktools.ai.core import JsonValue, TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.evaluation import (
    CandidateSlotRef, CandidateSpec, CaseRef, CaseSpec, ComparisonSpec, DatasetRef,
    DatasetSpec, EvaluationPolicy, EvaluationReadCutoff, EvaluationSpec, GatePolicy, RescoreRequest,
    ScoreBundle, ScoreComparisonSelection, ScoreSelection, ScorerSpec, ScoringInput, StartEvaluationRequest,
)
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.evaluation.engine import _service as evaluation_module
from linktools.ai.persistence.codec import decode_domain, encode_domain
from linktools.ai.task import Task, TaskNodeContext, TaskRef

from .test_evaluation_consumers import (
    EVALUATION_COMPLETION_TIMEOUT_SECONDS,
    CONTEXT,
    DIMENSION,
    PRINCIPAL,
    FixtureModels,
    echo,
    rule_scorer,
)
from .test_evaluation_evidence_read_reuse import assert_coordinator_completed
from .test_evaluation_retention import Offline
from .test_evaluation_scoring_semantics import UsageModels, capabilities


class Clock:
    def __init__(self) -> None:
        self.value = datetime.now(timezone.utc)

    def now(self) -> datetime:
        return self.value

    def advance(self, seconds: int) -> None:
        self.value += timedelta(seconds=seconds)


async def score(context: TaskNodeContext[None]) -> JsonValue:
    return ScoreBundle(dimensions={"exact_match": 1.0}, rationale="retained private explanation").to_mapping()


def test_usage_cutoff_observations_are_immutable_and_round_trip() -> None:
    targets = {"trial": True}
    scorers = {"selected": {"trial": True}, "other": {"trial": False}}
    cutoff = EvaluationReadCutoff("experiment", "a" * 64,
                                  target_usage_complete=targets, scorer_usage_complete=scorers)
    targets["trial"] = False
    scorers["selected"]["trial"] = False
    assert cutoff.target_usage_complete["trial"] and cutoff.scorer_usage_complete["selected"]["trial"]
    assert not cutoff.usage_complete
    assert decode_domain(encode_domain(cutoff), EvaluationReadCutoff) == cutoff
    with pytest.raises(TypeError):
        cutoff.scorer_usage_complete["selected"]["trial"] = False
    with pytest.raises(ValueError):
        EvaluationReadCutoff("experiment", "a" * 64, target_usage_complete={"trial": 1})


@pytest.mark.asyncio
async def test_usage_gate_uses_only_selected_scoring_work(monkeypatch: pytest.MonkeyPatch) -> None:
    models = UsageModels(True)
    target = Task("selection.target", echo, effect_policy="none")
    rule = Task("selection.rule", score, effect_policy="none")
    async with (
        Persistence.open('selected-usage', storage=PersistenceStorage.in_memory(), tenant_id='evaluation-consumers') as persistence_68,
        Runtime.open(persistence=persistence_68, context=CONTEXT, features=model_features(models, capabilities())) as runtime,
    ):
        judge = Task.from_agent("selection.judge", runtime.agents.get())
        async with (
            TaskEngine.open(target, rule, judge, persistence=persistence_68, context=CONTEXT) as engine,
            Evaluations.open(engine) as evaluations,
        ):
            dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("usage", 1), (
                CaseSpec.task(CaseRef("usage", "bad", 1), input={"answer": "bad"}, expected="bad"),
            )), principal=PRINCIPAL, idempotency_key="dataset")
            run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
                tuple(CandidateSpec(name, task=target.ref) for name in ("baseline", "candidate")),
                (rule_scorer(judge, slot="failing"), rule_scorer(rule, slot="rule")),
                policy=EvaluationPolicy(allow_volatile=True, model_fixtures=(models.contract,))), PRINCIPAL, "run"))
            assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            scoring = await run.rescore(RescoreRequest((rule_scorer(rule, slot="rule"),), "rescore"))
            assert (await scoring.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"

            async def no_new_usage(*args, **kwargs):
                raise AssertionError("a saved usage cutoff cannot observe later requests")

            for selected in ("rescore", "rule", "failing"):
                selection = ScoreSelection("failing" if selected == "failing" else "rule", "exact_match",
                                           scoring.experiment_id if selected == "rescore" else None)
                spec = ComparisonSpec(CandidateSlotRef(run.experiment_id, "baseline"), CandidateSlotRef(run.experiment_id, "candidate"),
                    (ScoreComparisonSelection(selection, selection),), gate_policy=GatePolicy(require_complete_usage=True))
                report = await evaluations.create_comparison_report(spec, principal=PRINCIPAL)
                assert ("unknown_required_usage" in report.gate_reasons) is (selected == "failing"), selected
                assert report.gate == ("inconclusive" if selected == "failing" else "pass"), selected

                with monkeypatch.context() as saved_cutoff:
                    saved_cutoff.setattr(evaluations._history, "graph_usage", no_new_usage)
                    repeated = await evaluations.create_comparison_report(replace(spec, cutoff=report.cutoff), principal=PRINCIPAL)
                    assert repeated.gate == report.gate and repeated.cutoff == report.cutoff, selected
                    assert await evaluations.get_report(report.report_id, principal=PRINCIPAL) == report, selected


@pytest.mark.asyncio
async def test_selected_rescore_cannot_hide_unknown_target_usage() -> None:
    class FailedTarget(FixtureModels):
        def materialize(self) -> FunctionModel:
            async def respond(messages, info):
                raise RuntimeError("target provider failed without usage")
                yield "unreachable"
            return FunctionModel(stream_function=respond)

    models = FailedTarget()
    rule = Task("selection.failed-target-score", score, effect_policy="none")
    async with (
        Persistence.open('target-usage', storage=PersistenceStorage.in_memory(), tenant_id='evaluation-consumers') as persistence_113,
        Runtime.open(persistence=persistence_113, context=CONTEXT, features=model_features(models, capabilities())) as runtime,
    ):
        target = Task.from_agent("selection.failed-target", runtime.agents.get())
        async with (
            TaskEngine.open(target, rule, persistence=persistence_113, context=CONTEXT) as engine,
            Evaluations.open(engine) as evaluations,
        ):
            scorer = replace(rule_scorer(rule), accepts_target_failure=True)
            dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("target-usage", 1), (
                CaseSpec.agent(CaseRef("target-usage", "one", 1), prompt="question"),
            )), principal=PRINCIPAL, idempotency_key="dataset")
            run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
                tuple(CandidateSpec(name, task=target.ref) for name in ("baseline", "candidate")), (scorer,),
                policy=EvaluationPolicy(allow_volatile=True, model_fixtures=(models.contract,))), PRINCIPAL, "run"))
            assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            rescored = await run.rescore(RescoreRequest((scorer,), "rescore"))
            assert (await rescored.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            selection = ScoreSelection("exact", "exact_match", rescored.experiment_id)
            report = await evaluations.create_comparison_report(ComparisonSpec(CandidateSlotRef(run.experiment_id, "baseline"),
                CandidateSlotRef(run.experiment_id, "candidate"), (ScoreComparisonSelection(selection, selection),),
                gate_policy=GatePolicy(require_complete_usage=True)), principal=PRINCIPAL)
            assert report.dimensions[0].complete_pairs == 1
            assert report.gate == "inconclusive" and "unknown_required_usage" in report.gate_reasons


@pytest.mark.asyncio
async def test_usage_gate_excludes_an_unselected_candidate() -> None:
    class SelectiveJudge(FixtureModels):
        def materialize(self) -> FunctionModel:
            async def respond(messages, info):
                prompt = [part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart)][-1]
                sample = ScoringInput.from_mapping(json.loads(prompt.split("\nDATA\n", 1)[1]))
                if sample.target_output == "bad":
                    raise RuntimeError("unselected candidate scorer has unknown usage")
                yield {0: DeltaToolCall(name=info.output_tools[0].name,
                    json_args=json.dumps({"dimensions": {"exact_match": 1.0}}))}
            return FunctionModel(stream_function=respond)

    async def good(context: TaskNodeContext[None]) -> JsonValue:
        return "good"

    models = SelectiveJudge()
    target, unrelated = Task("selection.good", good, effect_policy="none"), Task("selection.bad", echo, effect_policy="none")
    async with (
        Persistence.open('candidate-usage', storage=PersistenceStorage.in_memory(), tenant_id='evaluation-consumers') as persistence_153,
        Runtime.open(persistence=persistence_153, context=CONTEXT, features=model_features(models, capabilities())) as runtime,
    ):
        judge = Task.from_agent("selection.selective-judge", runtime.agents.get())
        async with (
            TaskEngine.open(target, unrelated, judge, persistence=persistence_153, context=CONTEXT) as engine,
            Evaluations.open(engine) as evaluations,
        ):
            dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("candidate-usage", 1), (
                CaseSpec.task(CaseRef("candidate-usage", "one", 1), input={"answer": "bad"}),
            )), principal=PRINCIPAL, idempotency_key="dataset")
            run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
                (CandidateSpec("baseline", task=target.ref), CandidateSpec("candidate", task=target.ref),
                 CandidateSpec("unselected", task=unrelated.ref)), (rule_scorer(judge),),
                policy=EvaluationPolicy(allow_volatile=True, model_fixtures=(models.contract,))), PRINCIPAL, "run"))
            assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            assert not (await run.create_report()).cutoff.usage_complete
            selection = ScoreSelection("exact", "exact_match")
            report = await evaluations.create_comparison_report(ComparisonSpec(CandidateSlotRef(run.experiment_id, "baseline"),
                CandidateSlotRef(run.experiment_id, "candidate"), (ScoreComparisonSelection(selection, selection),),
                gate_policy=GatePolicy(require_complete_usage=True)), principal=PRINCIPAL)
            assert report.gate == "pass"


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline", ("metadata", "content"))
async def test_saved_rescore_reports_expire_with_the_source_and_are_purged(
    monkeypatch: pytest.MonkeyPatch, deadline: str,
) -> None:
    clock = Clock()
    monkeypatch.setattr(evaluation_module, "_now", clock.now)
    target, rule = Task("retained.target", echo, effect_policy="none"), Task("retained.score", score, effect_policy="none")
    storage = PersistenceStorage.in_memory()
    policy = EvaluationPolicy(allow_volatile=True, **{deadline + "_retention_seconds": 60})
    async with (
        Persistence.open('derived-retention', storage=storage, tenant_id='evaluation-consumers') as persistence_183,
        TaskEngine.open(target, rule, persistence=persistence_183, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("retained", 1), (
            CaseSpec.task(CaseRef("retained", "one", 1), input={"answer": "yes"}),
        )), principal=PRINCIPAL, idempotency_key="dataset")
        run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
            (CandidateSpec("candidate", task=target.ref),), (rule_scorer(rule),), policy=policy), PRINCIPAL, "run"))
        assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
        clock.advance(30)
        scoring = await run.rescore(RescoreRequest((rule_scorer(rule),), "rescore"))
        assert (await scoring.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
        saved = await scoring.create_report()
        assert await evaluations.get_report(saved.report_id, principal=PRINCIPAL) == saved
        clock.advance(31)
        for read in (scoring.create_report, lambda: evaluations.get_report(saved.report_id, principal=PRINCIPAL)):
            with pytest.raises(AIError) as unavailable:
                await read()
            assert unavailable.value.code is ErrorCode.EVALUATION_EVIDENCE_UNAVAILABLE
        await evaluations.purge_expired(principal=PRINCIPAL, now=clock.now(), exclusive=Offline())
        with pytest.raises(AIError) as unavailable:
            await evaluations.get_report(saved.report_id, principal=PRINCIPAL)
        assert unavailable.value.code is ErrorCode.EVALUATION_EVIDENCE_UNAVAILABLE
        with pytest.raises(AIError):
            await persistence_183.evaluation.records.get_report(saved.report_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", (
    ErrorCode.EVALUATION_EVIDENCE_UNAVAILABLE, ErrorCode.STORAGE_INTEGRITY_ERROR, None,
))
async def test_coordinator_does_not_retry_unexpired_read_failures(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, code: ErrorCode | None,
) -> None:
    monkeypatch.setattr(evaluation_module.environ, "debug", False)
    reason = str(code) if code is not None else "RuntimeError"
    target = Task("source.target", echo, effect_policy="none")
    storage = PersistenceStorage.in_memory()
    async with (
        Persistence.open('unavailable-source', storage=storage, tenant_id='evaluation-consumers') as persistence_218,
        TaskEngine.open(target, persistence=persistence_218, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("source", 1), (
            CaseSpec.task(CaseRef("source", "one", 1), input={"answer": "yes"}),
        )), principal=PRINCIPAL, idempotency_key="dataset")
        attempts = 0

        async def unavailable(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            raise AIError(code, "private diagnostic context") if code is not None else RuntimeError("private diagnostic context")

        monkeypatch.setattr(evaluations, "_tick", unavailable)
        run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(
            dataset, (CandidateSpec("candidate", task=target.ref),),
            (ScorerSpec("human", TaskRef.deferred_input(), (DIMENSION,)),),
            policy=EvaluationPolicy(allow_volatile=True, metadata_retention_seconds=60),
        ), PRINCIPAL, "run"))

        async def stopped():
            while True:
                record = await persistence_218.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
                if record.dispositions and run.experiment_id not in evaluations._watchers:
                    return record
                await asyncio.sleep(0.01)

        record = await asyncio.wait_for(stopped(), 2)
        assert attempts == 1
        assert record.gate == "open"
        assert not record.intents
        assert record.dispositions[0].slot_id == "coordinator"
        assert record.dispositions[0].disposition.reason_code == reason
        assert record.dispositions[0].disposition.retryable
        diagnostics = [item for item in caplog.records
                       if f"experiment={run.experiment_id}" in item.getMessage()]
        assert any(f"reason={reason}" in item.getMessage() for item in diagnostics)
        assert not any(item.exc_info for item in diagnostics)
        assert "private diagnostic context" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline", ("metadata", "content"))
@pytest.mark.parametrize("boundary", (None, "tick", "projection"))
async def test_waiting_rescore_settles_when_its_source_lifetime_ends(
    monkeypatch: pytest.MonkeyPatch, deadline: str, boundary: str | None,
) -> None:
    clock = Clock()
    monkeypatch.setattr(evaluation_module, "_now", clock.now)
    target, rule = Task("source.target", echo, effect_policy="none"), Task("source.score", score, effect_policy="none")
    storage = PersistenceStorage.in_memory()
    async with (
        Persistence.open('waiting-source', storage=storage, tenant_id='evaluation-consumers') as persistence_262,
        TaskEngine.open(target, rule, persistence=persistence_262, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("source", 1), (
            CaseSpec.task(CaseRef("source", "one", 1), input={"answer": "yes"}),
        )), principal=PRINCIPAL, idempotency_key="dataset")
        run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
            (CandidateSpec("candidate", task=target.ref),), (rule_scorer(rule),),
            policy=EvaluationPolicy(allow_volatile=True, **{deadline + "_retention_seconds": 60})), PRINCIPAL, "run"))
        assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
        clock.advance(30)
        rescored = await run.rescore(RescoreRequest((ScorerSpec("human", TaskRef.deferred_input(), (DIMENSION,)),), "human"))

        async def ready():
            while True:
                pending = (await rescored.scores()).items[0]
                if pending.scorer_execution is not None:
                    graph = await engine.get(pending.scorer_graph.graph_id, principal=PRINCIPAL)
                    if next(node for node in (await graph.state()).node_states if node.node_id == "score").status is TaskStatus.WAITING:
                        return graph
                await asyncio.sleep(0.01)

        graph = await asyncio.wait_for(ready(), 10)
        paused, release = asyncio.Event(), asyncio.Event()
        if boundary is not None:
            method = "_require_content" if boundary == "tick" else "_inspect"
            original = getattr(evaluations, method)

            async def cross_deadline(*args, **kwargs):
                coordinator = evaluations._watchers.get(rescored.experiment_id)
                if asyncio.current_task() is coordinator and not paused.is_set():
                    if boundary == "tick":
                        await original(*args, **kwargs)
                    paused.set()
                    await release.wait()
                    if boundary == "tick":
                        return None
                return await original(*args, **kwargs)

            monkeypatch.setattr(evaluations, method, cross_deadline)
            await asyncio.wait_for(paused.wait(), 2)
        saved = await rescored.create_report()
        clock.advance(31)
        release.set()

        async def settled():
            while True:
                record = await persistence_262.evaluation.records.get(rescored.experiment_id, tenant_id=PRINCIPAL.tenant_id)
                if (record.gate != "open" and all(intent.released for intent in record.intents) and
                        any(item.disposition.terminal for item in record.dispositions)):
                    return record
                await asyncio.sleep(0.01)

        record = await asyncio.wait_for(settled(), 2)
        assert not record.scores
        assert not any(item.slot_id == "coordinator" for item in record.dispositions)
        assert (await graph.state()).status is TaskStatus.CANCELLED
        with pytest.raises(AIError) as unavailable:
            await evaluations.get_report(saved.report_id, principal=PRINCIPAL)
        assert unavailable.value.code is ErrorCode.EVALUATION_EVIDENCE_UNAVAILABLE
        await evaluations.purge_expired(principal=PRINCIPAL, now=clock.now(), exclusive=Offline())
        with pytest.raises(AIError):
            await persistence_262.evaluation.records.get_report(saved.report_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ("waiting", "running", "terminal"))
async def test_expired_launched_scoring_reaches_a_terminal_disposition_without_evidence(
    monkeypatch: pytest.MonkeyPatch, state: str,
) -> None:
    clock = Clock()
    monkeypatch.setattr(evaluation_module, "_now", clock.now)
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold(context: TaskNodeContext[None]) -> JsonValue:
        entered.set()
        await release.wait()
        return await score(context)

    target, rule = Task("expiry.target", echo, effect_policy="none"), Task("expiry.score", hold, effect_policy="none")
    scorer = ScorerSpec("exact", TaskRef.deferred_input(), (DIMENSION,)) if state == "waiting" else rule_scorer(rule)
    async with (
        Persistence.open('launched-expiry', storage=PersistenceStorage.in_memory(), tenant_id='evaluation-consumers') as persistence_342,
        TaskEngine.open(target, rule, persistence=persistence_342, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("expiry", 1), (
            CaseSpec.task(CaseRef("expiry", "one", 1), input={"answer": "yes"}),
        )), principal=PRINCIPAL, idempotency_key="dataset")
        run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
            (CandidateSpec("candidate", task=target.ref),), (scorer,),
            policy=EvaluationPolicy(allow_volatile=True, content_retention_seconds=60)), PRINCIPAL, "run"))

        async def ready():
            while True:
                pending = (await run.scores()).items[0]
                if pending.scorer_execution is not None:
                    graph = await engine.get(pending.scorer_graph.graph_id, principal=PRINCIPAL)
                    native = await graph.state()
                    score_node = next(node for node in native.node_states if node.node_id == "score")
                    if score_node.status is (TaskStatus.WAITING if state == "waiting" else TaskStatus.RUNNING):
                        return graph
                await asyncio.sleep(0.01)

        graph = await asyncio.wait_for(ready(), 10)
        if state == "terminal":
            release.set()
            assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
        clock.advance(61)

        async def no_expired_evidence(*args, **kwargs):
            raise AssertionError("expiry coordination must not read expired evidence")

        monkeypatch.setattr(evaluations, "read_evidence", no_expired_evidence)
        try:
            view = await assert_coordinator_completed(
                evaluations, run, timeout_seconds=1,
                completion="complete" if state == "terminal" else "cancelled",
            )
            assert view.progress.terminal_scores == view.progress.planned_scores == 1
            if state != "terminal":
                assert (await graph.state()).status is TaskStatus.CANCELLED
        finally:
            release.set()
