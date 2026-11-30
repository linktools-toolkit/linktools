#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cancellation owns the same native admission receipt as a concurrent start."""

from linktools.ai.persistence import Persistence
from linktools.ai.task.engine import TaskEngine
from linktools.ai.evaluation.engine import Evaluations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from linktools.ai.core import (
    AuthorizationAction, JsonValue, Principal, ResourceRef, TenantAuthorizationPolicy,
    service_principal,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.evaluation import (
    CandidateSpec, CaseRef, CaseSpec, DatasetRef, DatasetSpec, EvaluationSpec,
    StartEvaluationRequest,
)

from linktools.ai.persistence._evaluation_records import EvaluationRecord
from linktools.ai.task import Task, TaskNodeContext

from .test_evaluation_consumers import (
    CONTEXT, EVALUATION_COMPLETION_TIMEOUT_SECONDS, PRINCIPAL, echo, exact, rule_scorer,
)
from .test_evaluation_persistence import storage_for


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("local_sqlite", "sqlite"))
@pytest.mark.parametrize("winner", ("cancel", "start"))
async def test_admission_cancellation_fences_both_start_orderings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, winner: str,
) -> None:
    target_started = asyncio.Event()
    release_target = asyncio.Event()
    calls: list[str] = []

    async def target(context: TaskNodeContext[None]) -> JsonValue:
        calls.append("target")
        target_started.set()
        await release_target.wait()
        return context.input["answer"]

    async def score(context: TaskNodeContext[None]) -> JsonValue:
        calls.append("score")
        return await exact(context)

    target_task = Task("cancel-admission.target", target, effect_policy="none")
    scorer = Task("cancel-admission.score", score, effect_policy="none")
    storage = storage_for(backend, tmp_path)
    async with (
        Persistence.open('cancel-admission', storage=storage, tenant_id='evaluation-consumers') as persistence_55,
        TaskEngine.open(target_task, scorer, persistence=persistence_55, context=CONTEXT) as engine,
        Evaluations.open(engine) as evaluations,
    ):
        dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("cancel", 1), (
            CaseSpec.task(CaseRef("cancel", "one", 1), input={"answer": "yes"}, expected="yes"),
        )), principal=PRINCIPAL, idempotency_key="dataset")
        request = StartEvaluationRequest(EvaluationSpec(
            dataset, (CandidateSpec("current", task=target_task.ref),), (rule_scorer(scorer),),
        ), PRINCIPAL, "same-admission")
        entered, release = asyncio.Event(), asyncio.Event()
        reserve = persistence_55.evaluation.records.reserve_experiment
        delayed_gate = "open" if winner == "cancel" else "closed_cancel"

        async def paused(record: EvaluationRecord) -> EvaluationRecord:
            if record.gate == delayed_gate:
                entered.set()
                await release.wait()
            return await reserve(record)

        with monkeypatch.context() as patch:
            patch.setattr(persistence_55.evaluation.records, "reserve_experiment", paused)
            delayed = asyncio.create_task(
                evaluations.start(request) if winner == "cancel" else
                evaluations.cancel_admission(request)
            )
            try:
                await asyncio.wait_for(entered.wait(), 10)
                if winner == "cancel":
                    first = await evaluations.cancel_admission(request)
                    assert (await first.inspect()).completion == "cancelled"
                else:
                    first = await evaluations.start(request)
                    await asyncio.wait_for(target_started.wait(), 10)
                release.set()
                second = await asyncio.wait_for(delayed, EVALUATION_COMPLETION_TIMEOUT_SECONDS)
            finally:
                release.set()
                if not delayed.done():
                    delayed.cancel()
                await asyncio.gather(delayed, return_exceptions=True)
        assert first.experiment_id == second.experiment_id
        assert (await second.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "cancelled"
        record = await persistence_55.evaluation.records.get(first.experiment_id, tenant_id=PRINCIPAL.tenant_id)
        assert record is not None and record.gate == "closed_cancel"
        assert record.manifest.principal == PRINCIPAL
        assert calls == ([] if winner == "cancel" else ["target"])
        assert not any(item.scorer_slot_id is not None for item in record.intents)

        release_target.set()
        repeated = await evaluations.start(request)
        assert repeated.experiment_id == first.experiment_id
        assert (await repeated.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "cancelled"
        assert calls == ([] if winner == "cancel" else ["target"])
        repeated_cancel = await evaluations.cancel_admission(request)
        assert repeated_cancel.experiment_id == first.experiment_id
        assert (await repeated_cancel.inspect()).completion == "cancelled"


@pytest.mark.asyncio
async def test_admission_cancellation_preserves_authorization_and_request_identity(tmp_path: Path) -> None:
    authorized_resources: list[ResourceRef] = []

    class Authorization(TenantAuthorizationPolicy):
        denied: AuthorizationAction | None = None

        async def authorize(
            self, principal: Principal, action: AuthorizationAction, resource: ResourceRef,
        ) -> None:
            authorized_resources.append(resource)
            if action is self.denied:
                raise AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details={})
            await super().authorize(principal, action, resource)

    authorization = Authorization(PRINCIPAL.tenant_id)
    target = Task("cancel-security.target", echo, effect_policy="none")
    scorer = Task("cancel-security.score", exact, effect_policy="none")
    storage = storage_for("local_sqlite", tmp_path)
    async with (
        Persistence.open('cancel-security', storage=storage, tenant_id='evaluation-consumers') as persistence_130,
    ):
        async with (
            TaskEngine.open(target, scorer, persistence=persistence_130, context=CONTEXT, authorization=authorization) as engine,
            Evaluations.open(engine) as evaluations,
        ):
            dataset = await evaluations.publish_dataset(DatasetSpec(DatasetRef("cancel", 1), (
                CaseSpec.task(CaseRef("cancel", "one", 1), input={"answer": "yes"}, expected="yes"),
            )), principal=PRINCIPAL, idempotency_key="dataset")
            request = StartEvaluationRequest(EvaluationSpec(
                dataset, (CandidateSpec("current", task=target.ref),), (rule_scorer(scorer),),
            ), PRINCIPAL, "界" * 42 + "ab")
            assert request.idempotency_key not in repr(request)
            for action in (AuthorizationAction.EVALUATION_RUN, AuthorizationAction.EVALUATION_CANCEL):
                authorization.denied = action
                with pytest.raises(AIError) as denied:
                    await evaluations.cancel_admission(request)
                assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED
                assert authorized_resources[-1].id == hashlib.sha256(request.idempotency_key.encode("utf-8")).hexdigest()
                assert await persistence_130.evaluation.idempotency.get(
                    "evaluation.run", request.idempotency_key, tenant_id=PRINCIPAL.tenant_id,
                ) is None
            authorization.denied = None
            run = await evaluations.cancel_admission(request)
            for principal in (
                service_principal(PRINCIPAL.tenant_id, "other-owner"),
                service_principal("foreign", PRINCIPAL.principal_id),
            ):
                for operation in (evaluations.start, evaluations.cancel_admission):
                    with pytest.raises(AIError) as denied:
                        await operation(replace(request, principal=principal))
                    assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED
            changed = replace(request, spec=replace(request.spec, repetitions=2))
            for operation in (evaluations.start, evaluations.cancel_admission):
                with pytest.raises(AIError) as conflict:
                    await operation(changed)
                assert conflict.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
            assert (await run.inspect()).completion == "cancelled"
            assert all(request.idempotency_key not in repr(resource) for resource in authorized_resources)
            assert any(resource.id == run.experiment_id and
                       resource.owner_principal_id == PRINCIPAL.principal_id
                       for resource in authorized_resources)

            completed_request = replace(request, idempotency_key="completed-admission")
            completed = await evaluations.start(completed_request)
            assert (await completed.wait(timeout_seconds=EVALUATION_COMPLETION_TIMEOUT_SECONDS)).result.completion == "complete"
            cancelled = await evaluations.cancel_admission(completed_request)
            assert cancelled.experiment_id == completed.experiment_id
            assert (await cancelled.inspect()).completion == "complete"
