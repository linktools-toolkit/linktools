#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Native feature binding preserves wrappers, type ordering and run isolation."""
from ._runtime_test_helpers import model_features

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, CombinedCapability, WrapperCapability
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import RunContext

from linktools.ai.core import ExecutionStatus
from linktools.ai.capability import TraceCapability, TraceRun
from pydantic_ai_harness.step_persistence import StepPersistence
from tests.ai._runtime_test_helpers import native_checkpoint
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage

from .test_explicit_runtime_features import _FeatureModels, _features


@dataclass
class _ObservedWrapper(WrapperCapability):
    label: str = "wrapper"
    events: list[tuple[str, str, str]] = field(default_factory=list)

    async def before_run(self, ctx: RunContext) -> None:
        self.events.append((ctx.deps.execution_id, self.label, "before"))
        await super().before_run(ctx)

    async def after_run(self, ctx: RunContext, *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
        result = await super().after_run(ctx, result=result)
        self.events.append((ctx.deps.execution_id, self.label, "after"))
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
async def test_wrapped_features_keep_native_order_and_isolate_concurrent_runs(nested: bool) -> None:
    events: list[tuple[str, str, str]] = []
    trace = _ObservedTrace()
    inner = _ObservedWrapper(trace, label="inner", events=events)
    tree = (_ObservedWrapper(CombinedCapability([inner, native_checkpoint()]),
                             id="wrapped.features", label="outer", events=events) if nested else inner)
    features = _features(tree, retain_history=nested)
    state = PersistenceStorage.in_memory()
    async with Persistence.open('wrapped-features', storage=state) as persistence_47, Runtime.open(persistence=persistence_47, features=model_features(_FeatureModels(), features)) as runtime:
        executions = await asyncio.gather(*(runtime.agents.get().start(f"input {index}") for index in range(3)))
        results = await asyncio.gather(*(execution.wait(timeout_seconds=5) for execution in executions))
        assert all(result.result.status is ExecutionStatus.SUCCEEDED for result in results)
        for index, execution in enumerate(executions):
            expected = ([("outer", "before"), ("inner", "before"), ("inner", "after"), ("outer", "after")]
                        if nested else [("inner", "before"), ("inner", "after")])
            assert [(label, phase) for owner, label, phase in events if owner == execution.execution_id] == expected
            interactions = await execution.model_interactions()
            assert len(interactions.items) == 1
            assert interactions.items[0].execution_id == execution.execution_id
            transcript = await execution.transcript(include_content=True)
            assert [item.text for item in transcript.items] == [f"input {index}", "done"]
    assert inner.wrapped is trace
    assert set(trace.runs) == {execution.execution_id for execution in executions}
    assert len({id(handle) for _, handle in trace.runs.values()}) == len(executions)
    assert all(declaration is trace for declaration, _ in trace.runs.values())


@dataclass(kw_only=True, eq=False)
class _ObservedTrace(TraceCapability):
    events: list[tuple[str, str]] = field(default_factory=list)
    id: str | None = "runtime.trace"
    runs: dict[str, tuple[TraceCapability, TraceRun]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__init__()

    async def before_run(self, ctx: RunContext) -> None:
        self.events.append((ctx.deps.execution_id, "trace"))
        self.runs[ctx.deps.execution_id] = (self, ctx.deps.trace_runs[self.id])
        await super().before_run(ctx)


@dataclass(kw_only=True, eq=False)
class _RequiresFeatureTypes(AbstractCapability):
    events: list[tuple[str, str]] = field(default_factory=list)
    id: str | None = "test.requires-features"

    def get_ordering(self) -> CapabilityOrdering:
        features = (StepPersistence, TraceCapability)
        return CapabilityOrdering(requires=features, wraps=features)

    async def before_run(self, ctx: RunContext) -> None:
        self.events.append((ctx.deps.execution_id, "requires"))


@pytest.mark.asyncio
async def test_bound_features_preserve_public_types_and_subclass_hooks_for_native_ordering() -> None:
    events: list[tuple[str, str]] = []
    trace = _ObservedTrace(events=events)
    checkpoint = native_checkpoint()
    features = _features(trace, checkpoint, _RequiresFeatureTypes(events=events), retain_history=True)
    async with Persistence.open('type-ordering', storage=PersistenceStorage.in_memory()) as persistence_98, Runtime.open(persistence=persistence_98, features=model_features(_FeatureModels(), features)) as runtime:
        executions = await asyncio.gather(*(runtime.agents.get().start(str(index)) for index in range(2)))
        results = await asyncio.gather(*(execution.wait(timeout_seconds=5) for execution in executions))
        assert all(result.result.status is ExecutionStatus.SUCCEEDED for result in results)
        for execution in executions:
            assert [label for owner, label in events if owner == execution.execution_id] == ["requires", "trace"]
            assert len((await execution.model_interactions()).items) == 1
    assert set(trace.runs) == {execution.execution_id for execution in executions}
    assert len({id(handle) for _, handle in trace.runs.values()}) == len(executions)
    assert all(declaration is trace for declaration, _ in trace.runs.values())
    assert isinstance(checkpoint, StepPersistence)


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpoints", (False, True))
async def test_session_attempt_reuses_admitted_host_feature_policy(tmp_path, monkeypatch, checkpoints) -> None:
    from linktools.ai.capability import SessionCapability
    from linktools.ai.runtime import _agent_executor
    from .test_pending_session_projection import _SessionAuthorization

    policy_reads = 0
    reads_per_attempt = []
    resolve = _agent_executor._runtime_feature_policy
    execute = _agent_executor.AgentExecutor.execute_regenerable

    def count_policy_reads(contributions):
        nonlocal policy_reads
        policy_reads += 1
        return resolve(contributions)

    async def count_attempt(self, **kwargs):
        before = policy_reads
        try:
            return await execute(self, **kwargs)
        finally:
            reads_per_attempt.append(policy_reads - before)

    monkeypatch.setattr(_agent_executor, "_runtime_feature_policy", count_policy_reads)
    monkeypatch.setattr(_agent_executor.AgentExecutor, "execute_regenerable", count_attempt)
    events: list[tuple[str, str, str]] = []
    feature = _ObservedWrapper(AbstractCapability(), id="test.host-hook", label="host", events=events)
    features = model_features(_FeatureModels(), _features(feature, SessionCapability(checkpoints=checkpoints)))
    async with (
        Persistence.open("session-feature-policy", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as state,
        Runtime.open(persistence=state, features=features, authorization=_SessionAuthorization()) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        for index in range(2):
            if index == 1:
                features.capability(_ObservedWrapper(
                    AbstractCapability(), id="test.late-hook", label="late", events=events,
                ), scope="runtime")
            turn = await runtime.sessions.start_turn(
                "session", f"question {index}", agent="default", principal=principal, idempotency_key=f"request-{index}",
            )
            final = await turn.wait_final(timeout_seconds=5)
            assert final.status is ExecutionStatus.SUCCEEDED
            assert final.view["output"] == {"text": "done"}
    first, second = dict.fromkeys(execution_id for execution_id, _, _ in events)
    assert [(label, phase) for owner, label, phase in events if owner == first] == [
        ("host", "before"), ("host", "after"),
    ]
    assert sorted((label, phase) for owner, label, phase in events if owner == second) == [
        ("host", "after"), ("host", "before"), ("late", "after"), ("late", "before"),
    ]
    assert reads_per_attempt == [1, 1]
