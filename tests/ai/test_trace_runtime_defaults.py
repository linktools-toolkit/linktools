#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime Trace timing inherits only omitted declaration values."""

import pytest
from pydantic_ai.capabilities import WrapperCapability

from linktools.ai.capability import TraceCapability
from linktools.ai.core import CommitPolicy, ExecutionStatus
from linktools.ai.core.defaults import DEFAULTS
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence._trace_persistence import TracePersistence
from linktools.ai.runtime import Runtime

from ._runtime_test_helpers import model_features
from .test_explicit_runtime_features import _FeatureModels, _features


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_size", [None, 23])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_runtime_uses_trace_defaults_for_omitted_timing(monkeypatch, batch_size, wrapped):
    observed = []
    configure = TracePersistence.configure

    def record_configure(self, run_id, **options):
        observed.append((options["batch_size"], options["flush_interval"]))
        return configure(self, run_id, **options)

    monkeypatch.setattr(TracePersistence, "configure", record_configure)
    trace = TraceCapability(commit=CommitPolicy.batch(batch_size=batch_size))
    features = _features(WrapperCapability(trace) if wrapped else trace).with_defaults({
        "trace": {"batch_size": 19, "flush_interval": 0.25, "unrelated": True},
    })
    async with Persistence.open("trace-defaults", storage=PersistenceStorage.in_memory()) as persistence:
        async with Runtime.open(persistence=persistence, features=model_features(_FeatureModels(), features)) as runtime:
            execution = await runtime.agents.get().start("check")
            assert (await execution.wait(timeout_seconds=5)).result.status is ExecutionStatus.SUCCEEDED
    assert observed and set(observed) == {(19 if batch_size is None else 23, 0.25)}
    assert trace.commit.batch_size == (DEFAULTS["trace"]["batch_size"] if batch_size is None else 23)
    assert trace.commit.flush_interval == DEFAULTS["trace"]["flush_interval"]


@pytest.mark.asyncio
async def test_runtime_feature_capture_keeps_wrapped_trace_declaration_unchanged():
    trace = TraceCapability(commit=CommitPolicy.batch(flush_interval=0.5))
    wrapper = WrapperCapability(trace)
    group = _features(wrapper).with_defaults({"trace": {"batch_size": 19, "flush_interval": 0.25}})
    resolution = await group.resolve()
    captured = next(item.value for item in resolution.contributions if item.kind == "capability")
    assert isinstance(captured, WrapperCapability)
    assert captured.wrapped.commit.batch_size == 19
    assert captured.wrapped.commit.flush_interval == 0.5
    assert wrapper.wrapped is trace
    assert wrapper.wrapped.commit.batch_size == DEFAULTS["trace"]["batch_size"]
