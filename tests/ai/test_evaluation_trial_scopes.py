#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Evaluation launch intents own independent task execution and application resources."""

from linktools.ai.core import ExecutionContext
from ._runtime_test_helpers import model_features

from ._runtime_test_helpers import workspace_features

from linktools.ai.persistence import Persistence

import asyncio
import json
import shutil
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import FrozenInstanceError, dataclass, replace
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.agent import AgentInputCaptureRef
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import (
    ExecutionStatus, JsonValue, OperationKind, OperationLedgerRecord, OperationStatus, Principal,
    TaskStatus, canonical_sha256, deterministic_id, service_principal,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.evaluation import (
    CandidateSpec, CaseRef, CaseSpec, DatasetRef, DatasetSpec, DimensionContract,
    EvaluationManifest, EvaluationPolicy, EvaluationSpec, HumanScoreRequest, RescoreRequest,
    ScoreAttemptView, ScoreBundle, ScorerSpec,
    ScoringInput, StartEvaluationRequest, TargetTrialRef,
)
from linktools.ai.migrate import provision_database

from pydantic_ai_harness.step_persistence import StepPersistence
from tests.ai._runtime_test_helpers import native_checkpoint
from linktools.ai.evaluation.engine import Evaluations, EvaluationTrialScope
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.task.engine import TaskEngine, TaskGraphRun
from linktools.ai.storage import FilesystemObjectStore
from linktools.ai.persistence.codec import decode_domain, encode_domain
from linktools.ai.persistence.contracts import ExecutionRecord
from linktools.ai.persistence._evaluation_records import EvaluationLaunchIntent
from linktools.ai.evaluation.engine._scope import _EnteredTrialScope
from linktools.ai.task import (
    TaskGraphSubmission, TaskInvocationInputRef,
    Task, TaskGraph, TaskGraphState, TaskNode, TaskNodeContext, TaskRef,
    TaskSubmissionCancellation, TaskSubmissionRef,
)
from linktools.ai.workspace import Workspace

from .test_evaluation_consumers import EVALUATION_COMPLETION_TIMEOUT_SECONDS, FixtureModels
from ._runtime_test_helpers import _wait_for_committed


NAMESPACE = "evaluation-trial-scopes"
PRINCIPAL = service_principal("trial-scope-tenant", "admitted-owner")
CONTEXT = ExecutionContext(None)
DIMENSION = DimensionContract("quality", "number", "higher", 0, 1)
_SCOPE_CONTEXT = ContextVar[EvaluationTrialScope | None]("evaluation_trial_scope", default=None)


_UNSCOPED_MANIFEST_WIRE = """
{"$dataclass":"evaluation_manifest","fields":{
  "candidates":{"$tuple":[{"$dataclass":"evaluation_candidate_contract","fields":{
    "definition_contracts":{"$tuple":[]},"graph_template":null,"slot_id":"target",
    "task":{"$dataclass":"task_ref","fields":{"id":"target","revision":1}}}}]},
  "dataset":{"$dataclass":"evaluation_dataset_ref","fields":{"id":"dataset","revision":1}},
  "experiment_id":"experiment","input_mode":"fixed_input","kind":"experiment",
  "policy":{"$dataclass":"evaluation_policy","fields":{
    "allow_volatile":false,"content_retention_seconds":null,"cost_limit":null,"currency":null,
    "environment":{"$mapping":[]},"external_effects":"deny","human_timeout_seconds":86400.0,
    "max_trials":1000,"metadata_retention_seconds":null,"model_fixtures":{"$tuple":[]},
    "model_mode":"fixture_only","price_table":null,"scorer_concurrency":2,
    "scorer_graph_limits":{"$dataclass":"task_graph_limits","fields":{
      "max_budget":1000,"max_concurrency":8,"max_depth":8,"max_nodes":128}},
    "scorer_timeout_seconds":300.0,"target_concurrency":4,
    "target_graph_limits":{"$dataclass":"task_graph_limits","fields":{
      "max_budget":1000,"max_concurrency":8,"max_depth":8,"max_nodes":128}},
    "token_limit":null,"trial_timeout_seconds":300.0,"unknown_usage":"stop"}},
  "principal":{"$dataclass":"principal","fields":{
    "kind":"service","principal_id":"owner","tenant_id":"tenant"}},
  "scorers":{"$tuple":[{"$dataclass":"evaluation_scorer_contract","fields":{
    "accepts_target_failure":false,"accepts_target_kinds":{"$tuple":["execution","graph"]},
    "config":{"$mapping":[]},"dimensions":{"$tuple":[{"$dataclass":"evaluation_dimension_contract",
      "fields":{"direction":"higher","maximum":null,"minimum":null,"name":"quality","unit":"number"}}]},
    "evidence_policy":{"$dataclass":"evaluation_evidence_policy","fields":{
      "include_attachments":false,"include_input":true,"include_output":true,"include_trace":false}},
    "input_projection":{"$mapping":[["kind","task"],["version",1]]},"output_contract":{"$mapping":[]},
    "required":true,"rubric":null,"slot_id":"score",
    "task":{"$dataclass":"task_ref","fields":{"id":"score","revision":1}},"task_contract":{"$mapping":[]}}}]},
  "source_experiment_id":null,"source_trials":{"$tuple":[]},"trial_scope_required":false,
  "trials":{"$tuple":[{"$dataclass":"evaluation_trial_plan","fields":{
    "candidate_slot_id":"target","case_ref":{"$dataclass":"evaluation_case_ref","fields":{
      "case_id":"case","dataset_id":"dataset","revision":1}},"repetition":1,"trial_id":"trial"}}]}
}}
"""


def test_manifest_wire_defaults_scope_flag_and_scoped_mode_changes_identity() -> None:
    wire = json.loads(_UNSCOPED_MANIFEST_WIRE)
    unscoped = decode_domain(wire, EvaluationManifest)
    assert not unscoped.trial_scope_required
    assert encode_domain(unscoped) == wire
    assert unscoped.digest == "e3e3dbc2ebe07015c918f5bc0c1d1b9638408e8ede5f694cd7c8d3fcef994136"
    start = unscoped.to_mapping()
    start.pop("experiment_id")
    assert "trial_scope_required" not in start
    assert canonical_sha256(start) == "0580399011dde8221ae4856d8187620674736393c9d1ea34270792ca2901923b"

    scoped = replace(unscoped, trial_scope_required=True)
    assert scoped.digest != unscoped.digest
    scoped_start = scoped.to_mapping()
    scoped_start.pop("experiment_id")
    assert canonical_sha256(scoped_start) != canonical_sha256(start)
    assert decode_domain(encode_domain(scoped), EvaluationManifest) == scoped
    assert decode_domain(encode_domain(unscoped), EvaluationManifest) == unscoped

    del wire["fields"]["trial_scope_required"]
    restored_default = decode_domain(wire, EvaluationManifest)
    assert restored_default == unscoped
    assert restored_default.digest == unscoped.digest
    wire["fields"]["trial_scope_required"] = "false"
    with pytest.raises(AIError) as malformed:
        decode_domain(wire, EvaluationManifest)
    assert malformed.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


async def _until(predicate: Callable[[], bool]) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)


async def _score(context: TaskNodeContext[Path]) -> JsonValue:
    sample = ScoringInput.from_mapping(context.input)
    assert context.principal == PRINCIPAL
    assert sample.target_output == sample.expected == {"answer": "private case input"}
    assert (context.app / "retained.txt").read_text(encoding="utf-8") == "application-owned workspace"
    return ScoreBundle(dimensions={"quality": 1.0}).to_mapping()


def _scorer(task: Task[Path]) -> ScorerSpec:
    return ScorerSpec("quality", task.ref, (DIMENSION,))


async def _request(
    evaluations: Evaluations, tasks: tuple[Task[Path], ...], *, key: str = "start",
    policy: EvaluationPolicy | None = None,
) -> StartEvaluationRequest:
    dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("scoped", 1), (
        CaseSpec.task(CaseRef("scoped", "one", 1), input={"answer": "private case input"},
                      expected={"answer": "private case input"}),
    )), principal=PRINCIPAL, idempotency_key="publish")
    return StartEvaluationRequest(EvaluationSpec(
        dataset, (CandidateSpec("target", task=tasks[0].ref),), (_scorer(tasks[1]),),
        policy=policy or EvaluationPolicy(),
    ), PRINCIPAL, key)


class Scopes:
    def __init__(
        self, root: Path, storage: Persistence, make_storage: Callable[[], PersistenceStorage],
        tasks: tuple[Task[Path], ...], *, namespace: str = NAMESPACE,
        tenant_id: str = PRINCIPAL.tenant_id,
    ) -> None:
        self.root = root
        self.storage = storage
        self.make_storage = make_storage
        self.tasks = tasks
        self.namespace = namespace
        self.tenant_id = tenant_id
        self.opened: list[EvaluationTrialScope] = []
        self.closed: list[EvaluationTrialScope] = []
        self.workspaces: list[Path] = []
        self.engines: list[TaskEngine[Path]] = []
        self.stores: list[Persistence] = []

    @asynccontextmanager
    async def __call__(self, scope: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        experiment_id = scope.experiment_id
        assert experiment_id == scope.submission.admission.correlation["evaluation_experiment"]
        record = await self.storage.evaluation.records.get(experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert record is not None
        intent = next(item for item in record.intents if item.slot_id == scope.slot_id)
        assert intent.submission == scope.submission
        assert intent.trial == scope.trial
        assert intent.scorer_slot_id == scope.scorer_slot_id
        assert scope.principal == record.manifest.principal == PRINCIPAL
        assert scope.submission.admission.principal == PRINCIPAL
        with pytest.raises(FrozenInstanceError):
            scope.slot_id = "changed"

        workspace = self.root / scope.experiment_id / scope.slot_id
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "retained.txt").write_text("application-owned workspace", encoding="utf-8")
        child_storage = self.make_storage()
        token = _SCOPE_CONTEXT.set(scope)
        try:
            async with (
                Persistence.open(self.namespace, storage=child_storage, tenant_id=self.tenant_id) as persistence_206,
                TaskEngine.open(*self.tasks, persistence=persistence_206, context=ExecutionContext(workspace)) as child,
            ):
                assert child.persistence is not self.storage
                self.opened.append(scope)
                self.workspaces.append(workspace)
                self.engines.append(child)
                self.stores.append(child.persistence)
                yield child
        finally:
            try:
                if scope in self.opened:
                    self.closed.append(scope)
            finally:
                _SCOPE_CONTEXT.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("sqlite", "sql"))
async def test_scoped_targets_and_rescores_share_durable_facts_but_own_local_workspaces(
    tmp_path: Path, backend: str,
) -> None:
    calls: list[Path] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        assert context.principal == PRINCIPAL
        assert context.input == {"answer": "private case input"}
        calls.append(context.app)
        assert (context.app / "retained.txt").read_text(encoding="utf-8") == "application-owned workspace"
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))
    sql = None
    disposed: list[bool] = []
    if backend == "sql":
        sql = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'state.sqlite'}")
        await provision_database(sql)
        event.listen(sql.sync_engine, "engine_disposed", lambda engine: disposed.append(True))

    def make_storage() -> PersistenceStorage:
        if sql is None:
            return PersistenceStorage.sqlite(tmp_path / "state.sqlite")
        return PersistenceStorage.sql(sql, object_store=FilesystemObjectStore(tmp_path / "objects"))

    storage = make_storage()
    try:
        async with (
            Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_256,
            TaskEngine.open(*tasks, persistence=persistence_256, context=CONTEXT) as engine,
            Evaluations.open(engine) as evaluations,
        ):
            scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)
            request = await _request(evaluations, tasks)
            run = await evaluations.start(request, trial_scope=scopes)
            view = (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
            assert view.completion == "complete", view.needs_attention
            await _until(lambda: len(scopes.closed) == 2)
            assert len(calls) == 1
            assert [scope.scorer_slot_id for scope in scopes.opened] == [None, "quality"]
            assert all(scope.newly_prepared for scope in scopes.opened)
            assert len({id(child) for child in scopes.engines}) == 2
            assert len({id(store) for store in scopes.stores}) == 2
            assert len(set(scopes.workspaces)) == 2
            assert calls == scopes.workspaces[:1]
            assert all(not store.ready for store in scopes.stores)
            assert engine.persistence.ready
            assert (await run.scores()).items[0].score.dimensions == {"quality": 1.0}

            rescored = await run.rescore(RescoreRequest((_scorer(tasks[1]),), "rescore"),
                trial_scope=scopes)
            assert (await rescored.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            await _until(lambda: len(scopes.closed) == 3)
            assert len(calls) == 1
            assert scopes.opened[-1].scorer_slot_id == "quality"
            assert scopes.opened[-1].newly_prepared
            assert scopes.opened[-1].experiment_id == rescored.experiment_id
            assert scopes.opened[-1].trial.target_experiment_id == run.experiment_id
            assert (await rescored.scores()).items[0].score.dimensions == {"quality": 1.0}
            assert await evaluations.get_dataset(request.spec.dataset, principal=PRINCIPAL)
            if sql is not None:
                assert disposed == []
                async with sql.connect() as connection:
                    assert await connection.scalar(text("SELECT 1")) == 1
        assert disposed == []
    finally:
        if sql is not None:
            await sql.dispose()


@pytest.mark.asyncio
async def test_child_agent_reads_captured_input_with_its_own_model_and_runtime_binding(
    tmp_path: Path,
) -> None:
    planning_models = FixtureModels()
    children: list[tuple[EvaluationTrialScope, FixtureModels]] = []
    closed: list[EvaluationTrialScope] = []
    group = RuntimeFeatures[None]("scoped-agent")
    group.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
    body = b"private captured attachment"

    async def score(context: TaskNodeContext[None]) -> JsonValue:
        sample = ScoringInput.from_mapping(context.input)
        assert sample.target_output == sample.expected == {"text": "fixture answer"}
        assert "captured prompt" in json.dumps(sample.target_input)
        return ScoreBundle(dimensions={"quality": 1.0}).to_mapping()

    scorer = Task("scopes.agent-score", score, effect_policy="none")
    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_314,
        Runtime.open(persistence=persistence_314, context=CONTEXT, features=model_features(planning_models, group)) as runtime,
        AsyncExitStack() as owner_stack,
    ):
        target = Task.from_agent("scopes.agent", runtime.agents.get())
        engine = await owner_stack.enter_async_context(
            TaskEngine.open(target, scorer, persistence=persistence_314, context=CONTEXT))
        evaluations = await owner_stack.enter_async_context(Evaluations.open(engine))
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("agent-input", 1), (
            CaseSpec.agent(CaseRef("agent-input", "one", 1),
                prompt=("captured prompt", BinaryContent(body, media_type="text/plain")),
                expected={"text": "fixture answer"}),
        )), principal=PRINCIPAL, idempotency_key="publish-agent")
        case = (await evaluations.list_cases(dataset, principal=PRINCIPAL)).items[0]
        assert isinstance(case.input, AgentInputCaptureRef)

        @asynccontextmanager
        async def scope(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[None]]:
            record = await runtime._state.evaluation.records.get(descriptor.experiment_id, tenant_id=PRINCIPAL.tenant_id)
            assert any(intent.submission == descriptor.submission for intent in record.intents)
            models = FixtureModels()
            child_storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
            try:
                async with (
                    Persistence.open(NAMESPACE, storage=child_storage, tenant_id=PRINCIPAL.tenant_id) as persistence_332,
                    Runtime.open(persistence=persistence_332, context=CONTEXT, features=model_features(models, group)) as child,
                    AsyncExitStack() as child_stack,
                ):
                    child_target = Task.from_agent("scopes.agent", child.agents.get())
                    assert child_target.ref == target.ref
                    assert child_target.contract == target.contract
                    children.append((descriptor, models))
                    child_engine = await child_stack.enter_async_context(
                        TaskEngine.open(child_target, scorer, persistence=persistence_332, context=CONTEXT))
                    yield child_engine
            finally:
                closed.append(descriptor)

        run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
            (CandidateSpec("target", task=target.ref),), (ScorerSpec("quality", scorer.ref, (DIMENSION,)),),
            policy=EvaluationPolicy(model_fixtures=(planning_models.contract,))), PRINCIPAL, "start-agent"),
            trial_scope=scope)
        view = (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
        assert view.completion == "complete", view.needs_attention
        await _until(lambda: len(closed) == 2)
        assert planning_models.prompts == planning_models.attachments == []
        target_models = [models for descriptor, models in children if descriptor.scorer_slot_id is None]
        assert len(target_models) == 1
        assert target_models[0].prompts == ["captured prompt"]
        assert target_models[0].attachments == [body]
        assert all(models.prompts == [] for descriptor, models in children if descriptor.scorer_slot_id is not None)
        trial = (await run.trials()).items[0]
        evidence = await evaluations.read_evidence(trial.evidence_ref, principal=PRINCIPAL)
        assert evidence.target.output.value == {"text": "fixture answer"}
        assert "captured prompt" in json.dumps(evidence.input.value)
        scores = (await run.scores()).items
        assert len(scores) == 1 and scores[0].status == "valid"
        assert scores[0].score.dimensions == {"quality": 1.0}
        report = await run.create_report()
        assert report.scores[0].valid == 1 and report.scores[0].mean == 1.0


@dataclass(frozen=True)
class _AdmittedAgentSeed:
    dataset: DatasetRef
    capture: AgentInputCaptureRef
    submission: TaskGraphSubmission
    graph_id: str
    execution_id: str
    execution: ExecutionRecord
    bound_capture: TaskInvocationInputRef | None
    experiment_id: str
    scope: EvaluationTrialScope
    workspace: Path


async def _exercise_admitted_agent_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold_change: str | None,
    seed: _AdmittedAgentSeed | None = None,
) -> _AdmittedAgentSeed | None:
    model_entered, stop_owner = asyncio.Event(), asyncio.Event()
    completed_outputs: list[str] = []
    opened: list[tuple[EvaluationTrialScope, Path]] = []
    closed: list[EvaluationTrialScope] = []
    child_stores: list[Persistence] = []
    model_prompts: list[str] = []
    applied_hold_changes: list[str] = []
    interrupted = seed is None
    group = RuntimeFeatures[Path]("recoverable-scoped-agent")
    group.capability(native_checkpoint(database=tmp_path / "steps.sqlite"), scope="runtime")
    group.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())

    class RecoveringModels(FixtureModels):
        def __init__(self, *, interrupt: bool) -> None:
            super().__init__()
            self.interrupt = interrupt

        def materialize(self) -> FunctionModel:
            async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
                del info
                prompt = next(part.content for message in messages for part in message.parts
                              if isinstance(part, UserPromptPart))
                assert isinstance(prompt, str)
                model_prompts.append(prompt)
                if self.interrupt:
                    model_entered.set()
                    await stop_owner.wait()
                    raise RuntimeError("injected stopped execution owner")
                completed_outputs.append("fixture answer")
                yield "fixture answer"

            return FunctionModel(stream_function=respond)

    async def score(context: TaskNodeContext[Path]) -> JsonValue:
        assert context.principal == PRINCIPAL
        sample = ScoringInput.from_mapping(context.input)
        assert sample.target_output == sample.expected == {"text": "fixture answer"}
        assert "immutable recovery prompt" in json.dumps(sample.target_input)
        return ScoreBundle(dimensions={"quality": 1.0}).to_mapping()

    scorer = Task("scopes.recovery-score", score, effect_policy="none")

    @asynccontextmanager
    async def scope(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        workspace = tmp_path / "workspaces" / descriptor.experiment_id / descriptor.slot_id
        workspace.mkdir(parents=True, exist_ok=True)
        marker = workspace / "retained.txt"
        if descriptor.scorer_slot_id is None and not descriptor.newly_prepared:
            assert marker.read_text(encoding="utf-8") == "application-owned recovery workspace"
        elif not marker.exists():
            marker.write_text("application-owned recovery workspace", encoding="utf-8")
        group = workspace_features("recoverable-scoped-agent", workspace=Workspace.load(workspace))
        group.capability(native_checkpoint(database=tmp_path / "steps.sqlite"), scope="runtime")
        group.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
        models = RecoveringModels(interrupt=interrupted and descriptor.scorer_slot_id is None)
        child_storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
        token = _SCOPE_CONTEXT.set(descriptor)
        try:
            async with (
                Persistence.open(NAMESPACE, storage=child_storage, tenant_id=PRINCIPAL.tenant_id) as persistence_426,
                Runtime.open(persistence=persistence_426, context=ExecutionContext(workspace), features=model_features(models, group)) as child,
                AsyncExitStack() as child_stack,
            ):
                target = Task.from_agent("scopes.recovery-agent", child.agents.get())
                opened.append((descriptor, workspace))
                child_stores.append(child._state)
                with monkeypatch.context() as fault:
                    if models.interrupt:
                        backend = child._execution_service.runtime_backend()

                        async def commit_stopped_owner(
                            execution: ExecutionRecord, error: Exception, *,
                            agent_run_id: str | None = None, producer_generation: int | None = None,
                        ) -> ExecutionRecord:
                            del error, agent_run_id
                            return await backend._commit_recovery_required(
                                execution, AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED), (),
                                producer_generation=producer_generation,
                            )

                        fault.setattr(backend.terminal_outcomes, "commit_failure", commit_stopped_owner)
                    elif hold_change is not None:
                        backend = child._execution_service.runtime_backend()
                        original_resume = backend._commit_recovery_resume
                        repository = child._state.execution.executions

                        async def resume_with_hold_change(execution, **kwargs):
                            resumed = await original_resume(execution, **kwargs)
                            if hold_change == "release":
                                await repository.acquire_dependency_hold(
                                    execution.execution_id, tenant_id=child.default_principal.tenant_id,
                                    hold_id="concurrent-reader",
                                )
                            change = (repository.acquire_dependency_hold if hold_change == "acquire"
                                      else repository.release_dependency_hold)
                            await change(execution.execution_id, tenant_id=child.default_principal.tenant_id,
                                         hold_id="concurrent-reader")
                            applied_hold_changes.append(hold_change)
                            return resumed

                        fault.setattr(backend, "_commit_recovery_resume", resume_with_hold_change)
                    child_engine = await child_stack.enter_async_context(
                        TaskEngine.open(target, scorer, persistence=persistence_426, context=ExecutionContext(workspace)))
                    yield child_engine
        finally:
            closed.append(descriptor)
            _SCOPE_CONTEXT.reset(token)

    planning_models = FixtureModels()
    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    try:
        if seed is None:
            async with (
                Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_475,
                Runtime.open(persistence=persistence_475, context=CONTEXT, features=model_features(planning_models, group)) as runtime,
                AsyncExitStack() as owner_stack,
            ):
                target = Task.from_agent("scopes.recovery-agent", runtime.agents.get())
                engine = await owner_stack.enter_async_context(
                    TaskEngine.open(target, scorer, persistence=persistence_475, context=CONTEXT))
                evaluations = await owner_stack.enter_async_context(Evaluations.open(engine))
                dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("recoverable-agent", 1), (
                    CaseSpec.agent(CaseRef("recoverable-agent", "one", 1), prompt="immutable recovery prompt",
                                   expected={"text": "fixture answer"}),
                )), principal=PRINCIPAL, idempotency_key="publish-recoverable")
                capture = (await evaluations.list_cases(dataset, principal=PRINCIPAL)).items[0].input
                assert isinstance(capture, AgentInputCaptureRef)
                run = await evaluations.start(StartEvaluationRequest(EvaluationSpec(dataset,
                    (CandidateSpec("target", task=target.ref),), (ScorerSpec("quality", scorer.ref, (DIMENSION,)),),
                    policy=EvaluationPolicy(model_fixtures=(planning_models.contract,))), PRINCIPAL, "recoverable-start"),
                    trial_scope=scope)
                await asyncio.wait_for(model_entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
                record = await _wait_for_committed(
                    lambda: runtime._state.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id),
                    lambda value: value is not None and bool(value.intents) and value.intents[0].confirmed,
                    timeout=EVALUATION_COMPLETION_TIMEOUT_SECONDS,
                )
                original_submission = record.intents[0].submission
                graph_id = original_submission.graph.graph_id
                bound = await _wait_for_committed(
                    lambda: runtime._state.task.tasks.graph_state(graph_id, tenant_id=PRINCIPAL.tenant_id),
                    lambda value: value is not None and value.node_states[0].execution_id is not None,
                    timeout=EVALUATION_COMPLETION_TIMEOUT_SECONDS,
                )
                execution_id = bound.node_states[0].execution_id
                original = await runtime._state.execution.executions.get(execution_id, tenant_id=PRINCIPAL.tenant_id)
                checkpoint = await runtime._state.execution.executions.get(execution_id, tenant_id=PRINCIPAL.tenant_id)
                assert checkpoint is not None
                assert original.status is ExecutionStatus.STARTED
                stop_owner.set()
                assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "needs_attention"
                await _until(lambda: len(closed) == 1)
                stopped = await runtime._state.execution.executions.get(execution_id, tenant_id=PRINCIPAL.tenant_id)
                assert stopped.status is ExecutionStatus.RECOVERY_REQUIRED
                assert model_prompts == ["immutable recovery prompt"]
                assert completed_outputs == []
                experiment_id = run.experiment_id
            assert not runtime._state.ready and not child_stores[0].ready

            assert planning_models.prompts == []
            return _AdmittedAgentSeed(
                dataset, capture, original_submission, graph_id, execution_id, original,
                bound.nodes[0].input_capture, experiment_id, opened[0][0],
                opened[0][1].relative_to(tmp_path),
            )

        dataset, capture = seed.dataset, seed.capture
        original_submission, graph_id = seed.submission, seed.graph_id
        execution_id, original, experiment_id = seed.execution_id, seed.execution, seed.experiment_id
        reopened_models = FixtureModels()
        reopened = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
        async with (
            Persistence.open(NAMESPACE, storage=reopened, tenant_id=PRINCIPAL.tenant_id) as persistence_518,
            Runtime.open(persistence=persistence_518, context=CONTEXT, features=model_features(reopened_models, group)) as runtime,
            AsyncExitStack() as owner_stack,
        ):
            target = Task.from_agent("scopes.recovery-agent", runtime.agents.get())
            engine = await owner_stack.enter_async_context(
                TaskEngine.open(target, scorer, persistence=persistence_518, context=CONTEXT))
            evaluations = await owner_stack.enter_async_context(Evaluations.open(engine))
            resumed = await evaluations.reconcile(experiment_id, principal=PRINCIPAL,
                idempotency_key="recover-admitted-agent", trial_scope=scope)
            view = (await resumed.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
            assert view.completion == "complete", view.needs_attention
            await _until(lambda: len(closed) == 2)
            recovered_targets = [(descriptor, workspace) for descriptor, workspace in opened
                                 if descriptor.scorer_slot_id is None]
            [(reopened_scope, reopened_workspace)] = recovered_targets
            assert reopened_workspace == tmp_path / seed.workspace
            assert seed.scope.newly_prepared and not reopened_scope.newly_prepared
            assert reopened_scope == replace(seed.scope, newly_prepared=False)
            assert reopened_scope.submission == original_submission
            assert all(descriptor.principal == PRINCIPAL for descriptor, _ in opened)
            assert all((workspace / "retained.txt").exists() for _, workspace in opened)
            final_graph = await runtime._state.task.tasks.graph_state(graph_id, tenant_id=PRINCIPAL.tenant_id)
            assert final_graph.node_states[0].execution_id == execution_id
            assert final_graph.nodes[0].input_capture == seed.bound_capture
            current = await runtime._state.execution.executions.get(execution_id, tenant_id=PRINCIPAL.tenant_id)
            assert current.status is ExecutionStatus.SUCCEEDED
            assert current.principal_id == original.principal_id == PRINCIPAL.principal_id
            assert current.principal_kind == original.principal_kind == PRINCIPAL.kind
            assert current.stored_user_input == original.stored_user_input
            assert (await evaluations.list_cases(dataset, principal=PRINCIPAL)).items[0].input == capture
            trial = (await resumed.trials()).items[0]
            assert trial.subject.execution_id == execution_id
            assert trial.graph_ref.graph_id == graph_id
            evidence = await evaluations.read_evidence(trial.evidence_ref, principal=PRINCIPAL)
            assert evidence.target.output.value == {"text": "fixture answer"}
            scores = (await resumed.scores()).items
            assert len(scores) == 1 and scores[0].status == "valid"
            assert scores[0].score.dimensions == {"quality": 1.0}
            await evaluations.reconcile(experiment_id, principal=PRINCIPAL,
                idempotency_key="recover-admitted-agent", trial_scope=scope)
            assert completed_outputs == ["fixture answer"]
            assert model_prompts == ["immutable recovery prompt"]
            assert reopened_models.prompts == []
            assert set(applied_hold_changes) == ({hold_change} if hold_change is not None else set())
    finally:
        stop_owner.set()


@pytest.fixture(scope="module")
def admitted_agent_seed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, _AdmittedAgentSeed]:
    path = tmp_path_factory.mktemp("stopped-agent")
    with pytest.MonkeyPatch.context() as fault:
        seed = asyncio.run(_exercise_admitted_agent_recovery(path, fault, None))
    assert seed is not None
    return path, seed


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_change", (None, "acquire", "release"))
async def test_admitted_agent_reconciles_after_real_runtime_reopen_with_original_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold_change: str | None,
    admitted_agent_seed: tuple[Path, _AdmittedAgentSeed],
) -> None:
    path, seed = admitted_agent_seed
    shutil.copytree(path, tmp_path, dirs_exist_ok=True)
    await _exercise_admitted_agent_recovery(tmp_path, monkeypatch, hold_change, seed)


@pytest.mark.asyncio
@pytest.mark.parametrize("submitter", ("local", "foreign"))
async def test_human_score_resumes_only_in_the_coordinator_that_owns_its_scope(
    tmp_path: Path, submitter: str,
) -> None:
    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        return dict(context.input)

    task = Task("scopes.human-target", target, effect_policy="none")
    scorer = ScorerSpec("human", TaskRef.deferred_input(), (DIMENSION,))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage = make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_579,
        TaskEngine.open(task, persistence=persistence_579, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        scopes = Scopes(tmp_path / "owner", engine.persistence, make_storage, (task,))
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("human", 1), (
            CaseSpec.task(CaseRef("human", "one", 1), input={"answer": "private case input"}),
        )), principal=PRINCIPAL, idempotency_key="publish-human")
        request = StartEvaluationRequest(EvaluationSpec(dataset,
            (CandidateSpec("target", task=task.ref),), (scorer,)), PRINCIPAL, "start-human")
        run = await evaluations.start(request, trial_scope=scopes)

        async def waiting_score() -> ScoreAttemptView:
            while True:
                pending = (await run.scores()).items[0]
                if pending.scorer_graph is not None and pending.scorer_execution is not None:
                    state = await engine.persistence.task.tasks.graph_state(pending.scorer_graph.graph_id,
                        tenant_id=PRINCIPAL.tenant_id)
                    record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
                    if (any(intent.scorer_slot_id == "human" and intent.confirmed for intent in record.intents)
                            and any(node.node_id == "score" and node.status is TaskStatus.WAITING
                                    for node in state.node_states)):
                        return pending
                await asyncio.sleep(0.01)

        pending = await asyncio.wait_for(waiting_score(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        decision = HumanScoreRequest(pending.trial.trial_id, "human", pending.evidence_ref,
            ScoreBundle(dimensions={"quality": 1.0}), "human-decision")
        if submitter == "local":
            await run.submit_human_score(decision)
        else:
            foreign_storage = make_storage()
            async with (
                Persistence.open(NAMESPACE, storage=foreign_storage, tenant_id=PRINCIPAL.tenant_id) as persistence_608,
                TaskEngine.open(task, persistence=persistence_608, context=CONTEXT) as foreign,
                Evaluations.open(foreign) as foreign_evaluations,
            ):
                foreign_scopes = Scopes(tmp_path / "foreign", foreign.persistence, make_storage, (task,))
                observed = await foreign_evaluations.start(request,
                    trial_scope=foreign_scopes)
                assert observed.experiment_id == run.experiment_id
                await observed.submit_human_score(decision)
                view = (await observed.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
                assert view.completion == "complete", view.needs_attention
                assert (await observed.submit_human_score(decision)).status == "valid"
                assert foreign_scopes.opened == foreign_scopes.closed == []
        view = (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
        assert view.completion == "complete", view.needs_attention
        await _until(lambda: len(scopes.closed) == 2)
        scores = (await run.scores()).items
        assert len(scores) == 1 and scores[0].status == "valid"
        assert scores[0].score.dimensions == {"quality": 1.0}
        assert (await run.submit_human_score(decision)).status == "valid"
        assert [descriptor.scorer_slot_id for descriptor in scopes.opened] == [None, "human"]
        assert scopes.closed == scopes.opened


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", (
    "target_error", "cancel", "cancel_admission", "retention", "coordinator_close",
))
async def test_local_scope_is_closed_on_target_error_cancellation_and_coordinator_shutdown(
    tmp_path: Path, termination: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        entered.set()
        await release.wait()
        raise ValueError("offline target failure")

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage = make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_651,
        TaskEngine.open(*tasks, persistence=persistence_651, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)
        policy = (EvaluationPolicy(content_retention_seconds=60, metadata_retention_seconds=60)
                  if termination == "retention" else None)
        request = await _request(evaluations, tasks, policy=policy)
        run = await evaluations.start(request, trial_scope=scopes)
        try:
            await asyncio.wait_for(entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            if termination == "target_error":
                release.set()
                assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
                assert (await run.trials()).items[0].graph_status is TaskStatus.FAILED
            elif termination == "cancel":
                receipt_waiting, release_receipt, close_attempted = asyncio.Event(), asyncio.Event(), asyncio.Event()
                graph_reading, release_graph_read = asyncio.Event(), asyncio.Event()
                child_storage = scopes.stores[0]
                compare_and_swap = child_storage.task.operations.compare_and_swap
                close_scope = evaluations._close_trial_scope
                tick = evaluations._tick
                graph_state = evaluations._graph_state
                watcher = evaluations._watchers[run.experiment_id]
                inside_tick = ContextVar("evaluation_tick_observation", default=False)
                descriptor = scopes.opened[0]
                held_operations: list[str] = []

                async def observe_tick(*args: object, **kwargs: object) -> None:
                    token = inside_tick.set(True)
                    try:
                        await tick(*args, **kwargs)
                    finally:
                        inside_tick.reset(token)

                async def pause_graph_read(
                    intent: EvaluationLaunchIntent, principal: Principal,
                ) -> TaskGraphState | None:
                    if (asyncio.current_task() is watcher and inside_tick.get()
                            and intent.slot_id == descriptor.slot_id and not graph_reading.is_set()):
                        graph_reading.set()
                        await release_graph_read.wait()
                    return await graph_state(intent, principal)

                async def delay_cancel_receipt(
                    operation_id: str, *, tenant_id: str, expected_status: OperationStatus,
                    next_record: OperationLedgerRecord,
                ) -> OperationLedgerRecord:
                    if (next_record.operation_kind is OperationKind.TASK_CANCEL
                            and next_record.status is OperationStatus.SUCCEEDED):
                        held_operations.append(operation_id)
                        receipt_waiting.set()
                        await release_receipt.wait()
                    return await compare_and_swap(operation_id, tenant_id=tenant_id,
                        expected_status=expected_status, next_record=next_record)

                async def observe_close(key: tuple[str, str]) -> None:
                    if key == (descriptor.experiment_id, descriptor.slot_id):
                        close_attempted.set()
                    await close_scope(key)

                with monkeypatch.context() as pause:
                    pause.setattr(child_storage.task.operations, "compare_and_swap", delay_cancel_receipt)
                    pause.setattr(evaluations, "_close_trial_scope", observe_close)
                    pause.setattr(evaluations, "_tick", observe_tick)
                    pause.setattr(evaluations, "_graph_state", pause_graph_read)
                    cancelling = None
                    try:
                        await asyncio.wait_for(graph_reading.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
                        cancelling = asyncio.create_task(run.cancel(idempotency_key="cancel"))
                        await asyncio.wait_for(receipt_waiting.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
                        state = await engine.persistence.task.tasks.graph_state(descriptor.submission.graph.graph_id,
                            tenant_id=PRINCIPAL.tenant_id)
                        assert state.status is TaskStatus.CANCELLED
                        release_graph_read.set()
                        await asyncio.wait_for(close_attempted.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
                        assert scopes.closed == []
                        assert child_storage.ready
                        assert not cancelling.done()
                        receipt = await child_storage.task.operations.get(held_operations[0], tenant_id=PRINCIPAL.tenant_id)
                        assert receipt.status is OperationStatus.RUNNING
                        release_receipt.set()
                        await cancelling
                    finally:
                        release_graph_read.set()
                        release_receipt.set()
                        if cancelling is not None:
                            await asyncio.gather(cancelling, return_exceptions=True)
                view = (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
                assert view.completion == "cancelled", view.needs_attention
            elif termination == "cancel_admission":
                cancelled = await evaluations.cancel_admission(request, trial_scope=scopes)
                assert cancelled.experiment_id == run.experiment_id
                view = (await cancelled.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
                assert view.completion == "cancelled", view.needs_attention
            elif termination == "retention":
                record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
                graph_id = record.intents[0].submission.graph.graph_id

                class Offline:
                    @asynccontextmanager
                    async def offline_exclusivity(self) -> AsyncIterator[None]:
                        state = await engine.persistence.task.tasks.graph_state(graph_id, tenant_id=PRINCIPAL.tenant_id)
                        assert state.status is TaskStatus.CANCELLED
                        await evaluations.close()
                        yield

                purged = await evaluations.purge_expired(principal=PRINCIPAL,
                    now=record.metadata_expires_at + timedelta(seconds=1), exclusive=Offline())
                assert purged.evaluations == (run.experiment_id,)
            else:
                await evaluations.close()
            await _until(lambda: len(scopes.closed) == 1)
            await _until(lambda: all(not store.ready for store in scopes.stores))
            assert scopes.closed == scopes.opened
            assert all((workspace / "retained.txt").exists() for workspace in scopes.workspaces)
            assert engine.persistence.ready
        finally:
            release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ("interrupted_entry", "cancel_entry", "exit"))
async def test_scope_cleanup_failure_is_observable_without_repeating_context_exit(
    tmp_path: Path, boundary: str,
) -> None:
    class ScopeCleanupError(RuntimeError):
        pass

    entered, cleanup = asyncio.Event(), asyncio.Event()
    cleanup_attempts: list[EvaluationTrialScope] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage = make_storage()
    manager = AsyncExitStack()
    await manager.__aenter__()
    persistence = await manager.enter_async_context(
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id))
    engine = await manager.enter_async_context(TaskEngine.open(*tasks, persistence=persistence, context=CONTEXT))
    evaluations = await manager.enter_async_context(Evaluations.open(engine))
    scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)

    @asynccontextmanager
    async def broken_scope(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        try:
            async with scopes(descriptor) as engine:
                entered.set()
                if boundary != "exit":
                    await asyncio.Event().wait()
                yield engine
        finally:
            cleanup_attempts.append(descriptor)
            cleanup.set()
            raise ScopeCleanupError("application scope cleanup failed")

    try:
        run = await evaluations.start(await _request(evaluations, tasks),
            trial_scope=broken_scope)
        await asyncio.wait_for(entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        cancel_error = None
        if boundary == "exit":
            await asyncio.wait_for(cleanup.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        elif boundary == "cancel_entry":
            try:
                await run.cancel(idempotency_key="cancel-during-entry")
            except ScopeCleanupError as error:
                cancel_error = error
        close_error = None
        try:
            await evaluations.close()
        except ScopeCleanupError as error:
            close_error = error
        view = await run.inspect()
        assert cancel_error is not None or close_error is not None or any(
            issue.code == "ScopeCleanupError" for issue in view.needs_attention)
        if boundary == "cancel_entry":
            with pytest.raises(ScopeCleanupError):
                await evaluations.close()
        assert len(cleanup_attempts) == 1
        assert cleanup_attempts == scopes.opened == scopes.closed
        assert all(not child_storage.ready for child_storage in scopes.stores)
        assert all((workspace / "retained.txt").exists() for workspace in scopes.workspaces)
    finally:
        try:
            await manager.__aexit__(None, None, None)
        except ScopeCleanupError:
            pass
        finally:
            await engine.persistence.close()
    assert len(cleanup_attempts) == 1


@pytest.mark.asyncio
async def test_reconcile_attempts_every_owned_scope_cleanup_when_one_exit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ScopeCleanupError(RuntimeError):
        pass

    release = asyncio.Event()
    slots: list[str] = []
    exited: list[str] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        await release.wait()
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage = make_storage()
    manager = AsyncExitStack()
    await manager.__aenter__()
    persistence = await manager.enter_async_context(
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id))
    engine = await manager.enter_async_context(TaskEngine.open(*tasks, persistence=persistence, context=CONTEXT))
    evaluations = await manager.enter_async_context(Evaluations.open(engine))
    scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)

    @asynccontextmanager
    async def failing_scope(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        if descriptor.slot_id == slots[-1]:
            raise AIError(ErrorCode.BINDING_CONFLICT)
        try:
            async with scopes(descriptor) as engine:
                yield engine
        finally:
            exited.append(descriptor.slot_id)
            if descriptor.slot_id == slots[0]:
                raise ScopeCleanupError("first owned scope cleanup failed")

    try:
        request = await _request(evaluations, tasks)
        request = replace(request, spec=replace(request.spec, repetitions=3,
            policy=EvaluationPolicy(target_concurrency=3)))
        with monkeypatch.context() as initial:
            initial.setattr(evaluations, "_watch", lambda *args, **kwargs: None)
            run = await evaluations.start(request, trial_scope=failing_scope)
        record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        for plan in record.manifest.trials:
            trial = TargetTrialRef(run.experiment_id, plan.trial_id)
            slot = f"target:{trial.trial_id}"
            slots.append(slot)
            graph = TaskGraph(canonical_sha256({"experiment": run.experiment_id, "slot": slot}), (
                TaskNode("target", task=tasks[0], input={"answer": "private case input"}),
            ))
            submission = await engine.describe_submission(graph, principal=PRINCIPAL,
                idempotency_key=deterministic_id(run.experiment_id, "evaluation", slot),
                correlation={"evaluation_experiment": run.experiment_id,
                             "evaluation_trial": trial.trial_id, "evaluation_slot": slot})
            await engine.persistence.evaluation.records.register_launch_intent(run.experiment_id,
                EvaluationLaunchIntent(slot, trial, None, submission, None), capacity=3)
        assert scopes.opened == []
        with pytest.raises((AIError, ScopeCleanupError)) as failure:
            await evaluations.reconcile(run.experiment_id, principal=PRINCIPAL,
                idempotency_key="reconcile-cleanup", trial_scope=failing_scope)
        if isinstance(failure.value, AIError):
            assert failure.value.code is ErrorCode.BINDING_CONFLICT
        assert {descriptor.slot_id for descriptor in scopes.opened} == set(slots[:2])
        assert {descriptor.slot_id for descriptor in scopes.closed} == set(slots[:2])
        assert sorted(exited) == sorted(slots[:2])
        assert all(not child_storage.ready for child_storage in scopes.stores)
        assert all((workspace / "retained.txt").exists() for workspace in scopes.workspaces)
    finally:
        release.set()
        try:
            await manager.__aexit__(None, None, None)
        except ScopeCleanupError:
            pass
        finally:
            await engine.persistence.close()
    assert sorted(exited) == sorted(slots[:2])


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_live", (False, True))
async def test_cancel_before_admission_never_opens_a_trial_scope(
    tmp_path: Path, shared_live: bool,
) -> None:
    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        pytest.fail("a cancelled admission must never execute")

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))
    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    opened: list[EvaluationTrialScope] = []

    @asynccontextmanager
    async def scope(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        opened.append(descriptor)
        pytest.fail("a cancelled admission must not acquire application resources")
        yield

    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_946,
        Runtime.open(persistence=persistence_946, context=ExecutionContext(tmp_path if shared_live else None), features=workspace_features('workspace', workspace=Workspace.load(tmp_path)) if shared_live else None),
        TaskEngine.open(*tasks, persistence=persistence_946, context=ExecutionContext(tmp_path if shared_live else None)) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        request = await _request(evaluations, tasks,
            policy=EvaluationPolicy(external_effects="live" if shared_live else "deny"))
        cancelled = await evaluations.cancel_admission(request, trial_scope=scope)
        repeated = await evaluations.start(request, trial_scope=scope)
        assert cancelled.experiment_id == repeated.experiment_id
        if not shared_live:
            with pytest.raises(AIError) as mode_changed:
                await evaluations.start(request)
            assert mode_changed.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
        assert (await repeated.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "cancelled"
        record = await engine.persistence.evaluation.records.get(cancelled.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert record.intents == ()
        assert opened == []


@pytest.mark.asyncio
@pytest.mark.parametrize("child_environment", ("bare", "app", "workspace", "both"))
async def test_explicit_live_effects_run_in_each_trial_runtime_environment(
    tmp_path: Path, child_environment: str,
) -> None:
    calls: list[Path | None] = []
    opened: list[EvaluationTrialScope] = []
    closed: list[EvaluationTrialScope] = []
    child_stores: list[Persistence] = []
    output = tmp_path / "target-output.txt"

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        assert context.principal == PRINCIPAL
        calls.append(context.app)
        output.write_text(context.input["answer"], encoding="utf-8")
        return dict(context.input)

    async def score(context: TaskNodeContext[Path]) -> JsonValue:
        sample = ScoringInput.from_mapping(context.input)
        assert sample.target_output == sample.expected == {"answer": "private case input"}
        return ScoreBundle(dimensions={"quality": 1.0}).to_mapping()

    tasks = (Task("scopes.target", target, effect_policy="replay_safe"),
             Task("scopes.score", score, effect_policy="none"))
    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    workspace = workspace_features("workspace", workspace=Workspace.load(tmp_path))

    @asynccontextmanager
    async def scope(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        child_storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
        try:
            async with (
                Persistence.open(NAMESPACE, storage=child_storage, tenant_id=PRINCIPAL.tenant_id) as persistence_997,
                Runtime.open(persistence=persistence_997, context=ExecutionContext(tmp_path if child_environment in {'app', 'both'} else None), features=workspace if child_environment in {'workspace', 'both'} else None),
                TaskEngine.open(*tasks, persistence=persistence_997, context=ExecutionContext(tmp_path if child_environment in {'app', 'both'} else None)) as child,
            ):
                child_stores.append(child.persistence)
                opened.append(descriptor)
                yield child
        finally:
            closed.append(descriptor)

    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1008,
        Runtime.open(persistence=persistence_1008, context=ExecutionContext(tmp_path if child_environment == 'bare' else None), features=workspace if child_environment == 'bare' else None),
        TaskEngine.open(*tasks, persistence=persistence_1008, context=ExecutionContext(tmp_path if child_environment == 'bare' else None)) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        request = await _request(evaluations, tasks, policy=EvaluationPolicy(external_effects="live"))
        run = await evaluations.start(request, trial_scope=scope)
        view = (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
        await _until(lambda: bool(opened) and closed == opened)
        assert all(not child_storage.ready for child_storage in child_stores)
        assert engine.persistence.ready
        assert view.completion == "complete", view.needs_attention
        assert calls == [tmp_path if child_environment in {"app", "both"} else None]
        assert output.read_text(encoding="utf-8") == "private case input"
        assert [descriptor.scorer_slot_id for descriptor in opened] == [None, "quality"]
        assert (await run.scores()).items[0].score.dimensions == {"quality": 1.0}


@pytest.mark.asyncio
async def test_reconcile_preserves_unscoped_live_submission_with_app_and_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        assert context.principal == PRINCIPAL
        assert context.app == tmp_path
        calls.append("target")
        return dict(context.input)

    async def score(context: TaskNodeContext[Path]) -> JsonValue:
        assert context.principal == PRINCIPAL
        sample = ScoringInput.from_mapping(context.input)
        assert sample.target_output == sample.expected == {"answer": "private case input"}
        return ScoreBundle(dimensions={"quality": 1.0}).to_mapping()

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", score, effect_policy="none"))
    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1046,
        TaskEngine.open(*tasks, persistence=persistence_1046, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        request = await _request(evaluations, tasks, policy=EvaluationPolicy(external_effects="live"))
        with monkeypatch.context() as paused:
            paused.setattr(evaluations, "_watch", lambda *args, **kwargs: None)
            run = await evaluations.start(request)
        record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        trial = TargetTrialRef(run.experiment_id, record.manifest.trials[0].trial_id)
        slot = f"target:{trial.trial_id}"
        graph = TaskGraph(canonical_sha256({"experiment": run.experiment_id, "slot": slot}), (
            TaskNode("target", task=tasks[0], input={"answer": "private case input"}),
        ))
        submission = await engine.describe_submission(graph, principal=PRINCIPAL,
            idempotency_key=deterministic_id(run.experiment_id, "evaluation", slot),
            correlation={"evaluation_experiment": run.experiment_id,
                         "evaluation_trial": trial.trial_id, "evaluation_slot": slot})
        await engine.persistence.evaluation.records.register_launch_intent(run.experiment_id,
            EvaluationLaunchIntent(slot, trial, None, submission, None), capacity=1)
        assert not record.manifest.trial_scope_required
        assert calls == []
        assert await engine.persistence.task.admissions.submission_status(submission.ref) is None

    reopened = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    async with (
        Persistence.open(NAMESPACE, storage=reopened, tenant_id=PRINCIPAL.tenant_id) as persistence_1069,
        Runtime.open(persistence=persistence_1069, context=ExecutionContext(tmp_path), features=workspace_features('workspace', workspace=Workspace.load(tmp_path))),
        TaskEngine.open(*tasks, persistence=persistence_1069, context=ExecutionContext(tmp_path)) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        resumed = await evaluations.reconcile(run.experiment_id, principal=PRINCIPAL, idempotency_key="界" * 42 + "ab")
        view = (await resumed.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
        assert view.completion == "complete", view.needs_attention
        current = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        intent = next(item for item in current.intents if item.slot_id == slot)
        assert current.manifest == record.manifest
        assert intent.confirmed and intent.submission == submission
        assert intent.submission.admission.principal == PRINCIPAL
        completed_trial = (await resumed.trials()).items[0]
        assert completed_trial.graph_ref.graph_id == submission.graph.graph_id
        assert (await resumed.scores()).items[0].score.dimensions == {"quality": 1.0}
        graph = await engine.persistence.task.tasks.graph_state(submission.graph.graph_id, tenant_id=PRINCIPAL.tenant_id)
        assert graph.node_states[0].execution_id == completed_trial.subject.execution_id
        await evaluations.reconcile(run.experiment_id, principal=PRINCIPAL, idempotency_key="界" * 42 + "ab")
        assert (await resumed.trials()).items[0].graph_ref == completed_trial.graph_ref
        assert calls == ["target"]


@pytest.mark.asyncio
async def test_cancellation_seals_pending_entry_before_awaiting_the_native_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release_entry = asyncio.Event(), asyncio.Event()
    entry_cancelled, scope_closed = asyncio.Event(), asyncio.Event()
    fence_entered, release_target = asyncio.Event(), asyncio.Event()
    calls: list[JsonValue] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        calls.append(dict(context.input))
        await release_target.wait()
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage = make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1115,
        TaskEngine.open(*tasks, persistence=persistence_1115, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)

        @asynccontextmanager
        async def stubborn_entry(descriptor: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
            try:
                async with scopes(descriptor) as engine:
                    entered.set()
                    try:
                        await release_entry.wait()
                    except asyncio.CancelledError:
                        entry_cancelled.set()
                        await release_entry.wait()
                    yield engine
            finally:
                scope_closed.set()

        cancel_submission = engine.cancel_submission

        async def pause_fence(
            submission: TaskSubmissionRef, *, principal: Principal, idempotency_key: str,
        ) -> TaskSubmissionCancellation:
            fence_entered.set()
            release_entry.set()
            await asyncio.wait_for(scope_closed.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            return await cancel_submission(submission, principal=principal, idempotency_key=idempotency_key)

        run = await evaluations.start(await _request(evaluations, tasks),
            trial_scope=stubborn_entry)
        try:
            await asyncio.wait_for(entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            with monkeypatch.context() as pause:
                pause.setattr(engine, "cancel_submission", pause_fence)
                await run.cancel(idempotency_key="cancel-pending-entry")
            view = (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
            assert view.completion == "cancelled", view.needs_attention
            assert fence_entered.is_set() and entry_cancelled.is_set() and scope_closed.is_set()
            assert calls == []
            assert len(scopes.opened) == 1 and scopes.closed == scopes.opened
            assert not scopes.stores[0].ready
            assert await engine.persistence.task.admissions.submission_status(scopes.opened[0].submission.ref) == "cancelled"
        finally:
            release_entry.set()
            release_target.set()


@pytest.mark.asyncio
async def test_scope_creation_permission_is_local_once_and_failure_remains_cancellable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    joined = asyncio.Event()
    release = asyncio.Event()
    scopes: list[EvaluationTrialScope] = []
    calls: list[str] = []
    waiters = 0
    original_engine = _EnteredTrialScope.engine

    async def observe_waiter(self: _EnteredTrialScope) -> TaskEngine:
        nonlocal waiters
        waiters += 1
        if waiters == 2:
            joined.set()
        return await original_engine(self)

    monkeypatch.setattr(_EnteredTrialScope, "engine", observe_waiter)

    async def target(context: TaskNodeContext[None]) -> JsonValue:
        calls.append("target")
        return context.input

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    @asynccontextmanager
    async def missing_workspace(scope: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
        scopes.append(scope)
        entered.set()
        await release.wait()
        raise FileNotFoundError("trial_workspace_unavailable")
        yield  # pragma: no cover

    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1198,
        TaskEngine.open(*tasks, persistence=persistence_1198, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        run = await evaluations.start(await _request(evaluations, tasks),
            trial_scope=missing_workspace)
        await asyncio.wait_for(entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        assert len(scopes) == 1 and scopes[0].newly_prepared
        record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert len(record.intents) == 1
        submission = record.intents[0].submission
        assert await engine.persistence.task.admissions.submission_status(submission.ref) == "prepared"
        assert await engine.persistence.task.admissions.get(submission.graph.graph_id, tenant_id=PRINCIPAL.tenant_id) is None

        # A concurrent waiter uses the same reserved local entry, including
        # the one-time creator disposition, rather than opening another scope.
        reconcile = asyncio.create_task(evaluations.reconcile(run.experiment_id,
            principal=PRINCIPAL, idempotency_key="concurrent", trial_scope=missing_workspace))
        await asyncio.wait_for(joined.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        release.set()
        with pytest.raises(FileNotFoundError, match="trial_workspace_unavailable"):
            await reconcile
        assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "needs_attention"
        assert len(scopes) == 1

        with pytest.raises(FileNotFoundError, match="trial_workspace_unavailable"):
            await evaluations.reconcile(run.experiment_id, principal=PRINCIPAL, idempotency_key="retry", trial_scope=missing_workspace)
        assert len(scopes) == 2 and not scopes[1].newly_prepared
        assert scopes[1].submission == scopes[0].submission
        await run.cancel(idempotency_key="cancel-missing-workspace")
        cancelled = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert cancelled.gate == "closed_cancel" and all(intent.released for intent in cancelled.intents)
        assert len(scopes) == 2 and calls == []
        assert await engine.persistence.task.admissions.submission_status(submission.ref) == "cancelled"
        resumed = await evaluations.reconcile(run.experiment_id, principal=PRINCIPAL, idempotency_key="settle-cancellation", trial_scope=missing_workspace)
        assert (await resumed.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "cancelled"
        assert len(scopes) == 2 and calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery_boundary", ["native", "completed", "running", "read_error", "other_error"])
async def test_interrupted_scope_entry_closes_local_resources_and_reconciles_the_same_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recovery_boundary: str,
) -> None:
    entered = asyncio.Event()
    target_entered, release_target = asyncio.Event(), asyncio.Event()
    calls: list[Path] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        calls.append(context.app)
        target_entered.set()
        if recovery_boundary == "running":
            await release_target.wait()
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage = make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1261,
        TaskEngine.open(*tasks, persistence=persistence_1261, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)

        @asynccontextmanager
        async def suspended(scope: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
            async with scopes(scope) as engine:
                entered.set()
                await asyncio.Event().wait()
                yield engine

        run = await evaluations.start(await _request(evaluations, tasks),
            trial_scope=suspended)
        await asyncio.wait_for(entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        await evaluations.close()
        assert len(scopes.closed) == 1
        assert scopes.closed == scopes.opened
        assert calls == []
        record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert len(record.intents) == 1
        pending = record.intents[0]
        assert not pending.confirmed and not pending.released
        assert await engine.persistence.task.admissions.submission_status(pending.submission.ref) == "prepared"
        assert scopes.opened[0].newly_prepared
        experiment_id = run.experiment_id

    reopened = make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=reopened, tenant_id=PRINCIPAL.tenant_id) as persistence_1287,
        TaskEngine.open(*tasks, persistence=persistence_1287, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        resumed_scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)
        with pytest.raises(AIError) as missing_scope:
            await evaluations.reconcile(experiment_id, principal=PRINCIPAL, idempotency_key="missing-scope")
        assert missing_scope.value.code is ErrorCode.EVALUATION_INCOMPATIBLE
        assert calls == []
        recovered_terminal = []
        rejected = AIError(ErrorCode.AUTHORIZATION_DENIED if recovery_boundary == "other_error"
                           else ErrorCode.STORAGE_INTEGRITY_ERROR if recovery_boundary == "read_error"
                           else ErrorCode.TASK_NOT_READY,
                           "Simulated evaluation graph recovery read failure")
        if recovery_boundary != "native":
            recover = TaskGraphRun.recover

            async def recover_after_completion(self, *, idempotency_key=None):
                if recovery_boundary == "running":
                    await asyncio.wait_for(target_entered.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
                    assert (await self.state()).status is TaskStatus.RUNNING
                    raise rejected
                result = await self.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)
                assert result.result.status is TaskStatus.SUCCEEDED
                recovered_terminal.append(self.graph_id)
                if recovery_boundary == "other_error":
                    raise rejected
                if recovery_boundary == "read_error":
                    async def failed_read(self, *, include_content=False):
                        raise rejected
                    monkeypatch.setattr(TaskGraphRun, "state", failed_read)
                return await recover(self, idempotency_key=idempotency_key)

            monkeypatch.setattr(TaskGraphRun, "recover", recover_after_completion)
        if recovery_boundary in {"running", "read_error", "other_error"}:
            try:
                with pytest.raises(AIError) as failed:
                    await evaluations.reconcile(experiment_id, principal=PRINCIPAL, idempotency_key="resume", trial_scope=resumed_scopes)
                assert failed.value is rejected
                assert resumed_scopes.closed == resumed_scopes.opened
                assert len(calls) == 1
            finally:
                release_target.set()
            return
        resumed = await evaluations.reconcile(experiment_id, principal=PRINCIPAL, idempotency_key="resume", trial_scope=resumed_scopes)
        if recovery_boundary == "completed":
            assert recovered_terminal == [pending.submission.graph.graph_id]
        view = (await resumed.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
        assert view.completion == "complete", view.needs_attention
        await _until(lambda: len(resumed_scopes.closed) == 2)
        assert len(calls) == 1
        assert resumed_scopes.opened[0].submission == pending.submission
        assert resumed_scopes.opened[0].principal == PRINCIPAL
        assert not resumed_scopes.opened[0].newly_prepared
        assert resumed_scopes.opened[0] == replace(scopes.opened[0], newly_prepared=False)
        assert resumed_scopes.workspaces[0] == scopes.workspaces[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", ("namespace", "tenant", "definition_policy", "backing_store"))
async def test_incompatible_scope_engine_is_closed_before_target_execution(
    tmp_path: Path, mismatch: str,
) -> None:
    called: list[str] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        called.append("target")
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))
    child_tasks = ((Task("scopes.target", target, effect_policy="replay_safe"), tasks[1])
                   if mismatch == "definition_policy" else tasks)

    def make_child_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / ("other-state.sqlite" if mismatch == "backing_store" else "state.sqlite"))

    storage = PersistenceStorage.sqlite(tmp_path / "state.sqlite")
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1365,
        TaskEngine.open(*tasks, persistence=persistence_1365, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_child_storage, child_tasks,
            namespace="wrong-namespace" if mismatch == "namespace" else NAMESPACE,
            tenant_id="wrong-tenant" if mismatch == "tenant" else PRINCIPAL.tenant_id)
        run = await evaluations.start(await _request(evaluations, tasks),
            trial_scope=scopes)
        await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)
        await _until(lambda: bool(scopes.closed))
        await _until(lambda: all(not store.ready for store in scopes.stores))
        assert called == []
        assert scopes.closed == scopes.opened
        record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert record.dispositions
        assert any(item.disposition.reason_code in {
            str(ErrorCode.BINDING_CONFLICT), str(ErrorCode.EVALUATION_INCOMPATIBLE),
        } for item in record.dispositions)
        assert await engine.persistence.task.admissions.submission_status(scopes.opened[0].submission.ref) in {"prepared", "cancelled"}


@pytest.mark.asyncio
async def test_closing_one_coordinator_does_not_stop_another_experiments_child(
    tmp_path: Path,
) -> None:
    started_a, started_b = asyncio.Event(), asyncio.Event()
    release_a, release_b = asyncio.Event(), asyncio.Event()
    finished_a = asyncio.Event()

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        if context.app.is_relative_to(tmp_path / "a"):
            started_a.set()
            try:
                await release_a.wait()
            finally:
                finished_a.set()
        else:
            started_b.set()
            await release_b.wait()
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage_a, storage_b = make_storage(), make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage_a, tenant_id=PRINCIPAL.tenant_id) as persistence_1412,
        TaskEngine.open(*tasks, persistence=persistence_1412, context=CONTEXT) as first,
        Evaluations.open(first) as first_evaluations,
        Persistence.open(NAMESPACE, storage=storage_b, tenant_id=PRINCIPAL.tenant_id) as persistence_1413,
        TaskEngine.open(*tasks, persistence=persistence_1413, context=CONTEXT) as second,
        Evaluations.open(second) as second_evaluations,
    ):
        scopes_a = Scopes(tmp_path / "a", first.persistence, make_storage, tasks)
        scopes_b = Scopes(tmp_path / "b", second.persistence, make_storage, tasks)
        run_a = await first_evaluations.start(await _request(first_evaluations, tasks, key="first"),
            trial_scope=scopes_a)
        run_b = await second_evaluations.start(await _request(second_evaluations, tasks, key="second"),
            trial_scope=scopes_b)
        try:
            await asyncio.wait_for(asyncio.gather(started_a.wait(), started_b.wait()),
                                   EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            await second_evaluations.close()
            assert scopes_b.closed == scopes_b.opened
            assert len(scopes_b.closed) == 1
            assert scopes_a.closed == []
            assert not finished_a.is_set()
            assert first.persistence.ready and second.persistence.ready
            record_b = await second.persistence.evaluation.records.get(run_b.experiment_id, tenant_id=PRINCIPAL.tenant_id)
            assert len(record_b.intents) == 1
            release_a.set()
            assert (await run_a.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            await _until(lambda: len(scopes_a.closed) == 2)
            assert (await run_a.scores()).items[0].status == "valid"
        finally:
            release_a.set()
            release_b.set()


@pytest.mark.asyncio
async def test_remote_logical_release_does_not_claim_another_coordinators_scope_is_closed(
    tmp_path: Path,
) -> None:
    target_started, release_target = asyncio.Event(), asyncio.Event()
    teardown_started, release_teardown = asyncio.Event(), asyncio.Event()
    target_calls: list[Path] = []

    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        target_calls.append(context.app)
        target_started.set()
        await release_target.wait()
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    storage_a, storage_b = make_storage(), make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage_a, tenant_id=PRINCIPAL.tenant_id) as persistence_1464,
        TaskEngine.open(*tasks, persistence=persistence_1464, context=CONTEXT) as first,
        Evaluations.open(first) as first_evaluations,
        Persistence.open(NAMESPACE, storage=storage_b, tenant_id=PRINCIPAL.tenant_id) as persistence_1465,
        TaskEngine.open(*tasks, persistence=persistence_1465, context=CONTEXT) as second,
        Evaluations.open(second) as second_evaluations,
    ):
        scopes_a = Scopes(tmp_path / "a", first.persistence, make_storage, tasks)
        scopes_b = Scopes(tmp_path / "b", second.persistence, make_storage, tasks)

        @asynccontextmanager
        async def delayed_teardown(scope: EvaluationTrialScope) -> AsyncIterator[TaskEngine[Path]]:
            async with scopes_a(scope) as engine:
                try:
                    yield engine
                finally:
                    if scope.scorer_slot_id is None:
                        teardown_started.set()
                        await release_teardown.wait()

        request = await _request(first_evaluations, tasks)
        run_a = await first_evaluations.start(request,
            trial_scope=delayed_teardown)
        try:
            await asyncio.wait_for(target_started.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)

            async def confirmed() -> None:
                while True:
                    record = await first.persistence.evaluation.records.get(run_a.experiment_id, tenant_id=PRINCIPAL.tenant_id)
                    if any(intent.scorer_slot_id is None and intent.confirmed for intent in record.intents):
                        return
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(confirmed(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            run_b = await second_evaluations.start(request,
                trial_scope=scopes_b)
            assert run_b.experiment_id == run_a.experiment_id
            release_target.set()
            await asyncio.wait_for(teardown_started.wait(), EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            view = (await run_b.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result
            assert view.completion == "complete", view.needs_attention
            record = await second.persistence.evaluation.records.get(run_b.experiment_id, tenant_id=PRINCIPAL.tenant_id)
            assert all(intent.released for intent in record.intents)
            assert scopes_a.closed == []
            assert scopes_a.stores[0].ready
            assert len(target_calls) == 1
            assert all(scope.scorer_slot_id is not None for scope in scopes_b.opened)
            await second_evaluations.close()
            assert scopes_a.closed == []
        finally:
            release_target.set()
            release_teardown.set()
        await _until(lambda: len(scopes_a.closed) == 1)


@pytest.mark.asyncio
async def test_retention_never_deletes_application_owned_trial_workspaces(tmp_path: Path) -> None:
    async def target(context: TaskNodeContext[Path]) -> JsonValue:
        return dict(context.input)

    tasks = (Task("scopes.target", target, effect_policy="none"),
             Task("scopes.score", _score, effect_policy="none"))

    def make_storage() -> PersistenceStorage:
        return PersistenceStorage.sqlite(tmp_path / "state.sqlite")

    class Offline:
        @asynccontextmanager
        async def offline_exclusivity(self) -> AsyncIterator[None]:
            yield

    storage = make_storage()
    async with (
        Persistence.open(NAMESPACE, storage=storage, tenant_id=PRINCIPAL.tenant_id) as persistence_1533,
        TaskEngine.open(*tasks, persistence=persistence_1533, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        scopes = Scopes(tmp_path / "workspaces", engine.persistence, make_storage, tasks)
        policy = EvaluationPolicy(content_retention_seconds=60, metadata_retention_seconds=60)
        run = await evaluations.start(await _request(evaluations, tasks, policy=policy),
            trial_scope=scopes)
        assert (await run.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
        await _until(lambda: len(scopes.closed) == 2)
        record = await engine.persistence.evaluation.records.get(run.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        purged = await evaluations.purge_expired(principal=PRINCIPAL,
            now=record.metadata_expires_at + timedelta(seconds=1), exclusive=Offline())
        assert purged.evaluations == (run.experiment_id,)
        assert all((workspace / "retained.txt").read_text(encoding="utf-8") == "application-owned workspace"
                   for workspace in scopes.workspaces)
        assert scopes.closed == scopes.opened
