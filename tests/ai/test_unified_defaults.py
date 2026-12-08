#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Namespaced defaults freeze at declaration and resolve before durable binding."""
from linktools.ai.model import create_model_binding

from dataclasses import dataclass, replace

import pytest
from pydantic_ai.capabilities import AbstractCapability

from linktools.ai.agent import AgentCompiler
from linktools.ai.runtime import RuntimeFeatures

from linktools.ai.spec import AgentSpec


def _compiler(defaults=None, candidates=()):
    return AgentCompiler(
        models={"default": create_model_binding(api='openai', model="gpt-test")},
        candidates=candidates, agents={}, defaults=defaults,
    )


@pytest.mark.asyncio
async def test_nested_defaults_are_detached_from_inputs_and_reads():
    original = {"agent": {"tool_retries": 5}, "custom.search": {"options": [1, 2]}}
    features = RuntimeFeatures("defaults", defaults=original)
    original["agent"]["tool_retries"] = 99
    original["custom.search"]["options"].append(3)
    features.defaults["agent"]["tool_retries"] = 88
    capture = await features.resolve()
    capture.defaults["custom.search"]["options"].append(4)
    assert dict(capture.defaults) == {
        "agent": {"tool_retries": 5}, "custom.search": {"options": [1, 2]},
    }
    compiled = _compiler(capture.defaults).compile(AgentSpec("agent", output_retries=0))
    assert (compiled.spec.tool_retries, compiled.spec.output_retries) == (5, 0)
    with pytest.raises(AttributeError):
        features.defaults = {}
    assert replace(capture, defaults={"agent": {"tool_retries": 9}}).defaults != capture.defaults


@pytest.mark.parametrize("value", (None, True, -1, 1.5, "5"))
def test_agent_consumer_rejects_invalid_retry_defaults(value):
    with pytest.raises((TypeError, ValueError)):
        _compiler({"agent": {"tool_retries": value}})


def test_agent_consumer_rejects_unknown_keys_without_restricting_custom_namespaces():
    with pytest.raises(TypeError):
        _compiler({"agent": {"tool_retry": 5}})
    compiled = _compiler({"custom.search": {"tool_retry": None}}).compile(AgentSpec("agent"))
    assert compiled.spec.tool_retries == 3


@pytest.mark.parametrize("value", (None, 2, [], "settings"))
def test_namespaces_must_be_objects(value):
    with pytest.raises(TypeError):
        RuntimeFeatures("defaults", defaults={"custom.search": value})


@pytest.mark.asyncio
async def test_custom_consumer_resolves_same_named_setting_into_existing_contract():
    @dataclass(frozen=True)
    class SearchSettings:
        tool_retries: int

    class SearchCapability(AbstractCapability):
        id = "custom.search"

        def __init__(self, settings):
            self.settings = settings

    features = RuntimeFeatures("custom", defaults={
        "agent": {"tool_retries": 5}, "custom.search": {"tool_retries": 10},
    })
    settings = SearchSettings(**features.defaults["custom.search"])
    features.capability(SearchCapability(settings), scope="agent", config={"tool_retries": settings.tool_retries})
    capture = await features.resolve()
    compiler = _compiler(capture.defaults, capture.contributions)
    saved = compiler.bind(compiler.compile(AgentSpec("agent"))).binding_contract
    assert saved.agent_spec.tool_retries == 5
    assert capture.contributions[0].value.settings.tool_retries == 10
    assert capture.contributions[0].contract["config"] == {"tool_retries": 10}
    restored = _compiler({"agent": {"tool_retries": 9}}, capture.contributions).restore(saved)
    assert restored.compiled_agent.spec.tool_retries == 5


@pytest.mark.parametrize("name", ("tool_retries", "output_retries"))
def test_removed_retry_keywords_have_no_alias(name):
    with pytest.raises(TypeError):
        RuntimeFeatures("defaults", **{name: 3})
    with pytest.raises(TypeError):
        AgentCompiler(models={"default": create_model_binding(api='openai', model="gpt-test")},
                      candidates=(), agents={}, **{name: 3})


@pytest.mark.asyncio
async def test_task_feature_defaults_apply_to_runtime_bound_engines(monkeypatch):
    from linktools.ai import Runtime
    from linktools.ai.core import TaskStatus
    from linktools.ai.errors import AIError, ErrorCode, ObservationError
    from linktools.types import MISSING
    from linktools.ai.observe import WaitResult
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.task import TaskGraphInfo, TaskGraphState
    from linktools.ai.task.engine import _run

    features = RuntimeFeatures(defaults={"task": {
        "model_refresh_interval_seconds": 2.5, "stream_reconnect_attempts": 1,
    }})
    async with Runtime.open("task-defaults", storage=PersistenceStorage.in_memory(), features=features) as runtime:
        engine = await runtime.tasks.create()
        assert engine.model_refresh_interval_seconds == 2.5

        async def inspect(graph_id, *, principal):
            return TaskGraphInfo(graph_id, TaskStatus.PENDING, (), ())

        monkeypatch.setattr(engine._graph_service, "inspect", inspect)
        graph = await engine.get("graph")
        attempts = []

        async def observe(**kwargs):
            attempts.append(kwargs["cursor"])
            if kwargs["cursor"] is None:
                raise ObservationError("stream", cursor="acked")
            return WaitResult(TaskGraphState("graph", TaskStatus.SUCCEEDED, (), ()), "acked")

        monkeypatch.setattr(_run, "wait_for_result", observe)
        await graph.wait(raise_on_stream_error=True)
        assert attempts == [None, "acked"]
        attempts.clear()
        await graph.wait(raise_on_stream_error=True, stream_reconnect_attempts=MISSING)
        assert attempts == [None, "acked"]

        attempts.clear()
        with pytest.raises(ObservationError):
            await graph.wait(raise_on_stream_error=True, stream_reconnect_attempts=0)
        assert attempts == [None]

        with pytest.raises(AIError) as caught:
            await graph.wait(raise_on_stream_error=True, stream_reconnect_attempts=None)
        assert caught.value.code is ErrorCode.REQUEST_FIELD_INVALID


@pytest.mark.asyncio
async def test_stream_feature_default_is_shared_and_explicit_timeout_wins(monkeypatch):
    from linktools.ai import Runtime
    from linktools.ai.core import TaskStatus
    from linktools.ai.errors import AIError, ErrorCode
    from linktools.types import MISSING
    from linktools.ai.evaluation.engine import EvaluationRun
    from linktools.ai.evaluation.engine import _service as evaluation_service
    from linktools.ai.execution import handle
    from linktools.ai.observe import WaitResult
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.task import TaskGraphInfo, TaskGraphState
    from linktools.ai.task.engine import _run

    async def wait_for_result(**kwargs):
        return WaitResult(TaskGraphState("graph", TaskStatus.SUCCEEDED, (), ()), None)

    seen = []

    async def observe(**kwargs):
        seen.append((kwargs["scope"], kwargs["close_timeout_seconds"]))
        return await wait_for_result(**kwargs)

    for module in (_run, handle, evaluation_service):
        monkeypatch.setattr(module, "wait_for_result", observe)
    features = RuntimeFeatures(defaults={"stream": {"close_timeout_seconds": 2.0}})
    async with Runtime.open("stream-defaults", storage=PersistenceStorage.in_memory(), features=features) as runtime:
        engine = await runtime.tasks.create()

        async def inspect(graph_id, *, principal):
            return TaskGraphInfo(graph_id, TaskStatus.PENDING, (), ())

        monkeypatch.setattr(engine._graph_service, "inspect", inspect)
        graph = await engine.get("graph")
        evaluation = EvaluationRun(await runtime.evaluations.create(engine), "evaluation", runtime.default_principal)
        execution = runtime._execution_handle("execution", runtime.default_principal)
        for observer in (graph, execution, evaluation):
            await observer.wait()
            await observer.wait(close_timeout_seconds=0.5)
            await observer.wait(close_timeout_seconds=MISSING)
            for value in (None, "default"):
                with pytest.raises(AIError) as caught:
                    await observer.wait(close_timeout_seconds=value)
                assert caught.value.code is ErrorCode.REQUEST_FIELD_INVALID

    assert seen == [
        ("task_graph", 2.0), ("task_graph", 0.5), ("task_graph", 2.0),
        ("execution", 2.0), ("execution", 0.5), ("execution", 2.0),
        ("evaluation", 2.0), ("evaluation", 0.5), ("evaluation", 2.0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [False, 0, None, "5"])
async def test_stream_default_requires_positive_seconds(value):
    from linktools.ai import Runtime
    from linktools.ai.errors import AIError, ErrorCode
    from linktools.ai.persistence import PersistenceStorage

    features = RuntimeFeatures(defaults={"stream": {"close_timeout_seconds": value}})
    with pytest.raises(AIError) as caught:
        async with Runtime.open("invalid-stream-default", storage=PersistenceStorage.in_memory(), features=features):
            pytest.fail("invalid feature defaults must not open a ready Runtime")
    assert caught.value.code is ErrorCode.REQUEST_FIELD_INVALID


@pytest.mark.asyncio
async def test_shared_builtin_defaults_do_not_leak_runtime_overrides():
    from linktools.types import MISSING

    from linktools.ai import Runtime
    from linktools.ai.core.defaults import DEFAULTS
    from linktools.ai.persistence import PersistenceStorage
    from linktools.ai.task.engine import TaskEngine

    assert isinstance(DEFAULTS, dict)
    assert DEFAULTS["task"] == {"model_refresh_interval_seconds": 1.0, "stream_reconnect_attempts": 0}
    assert DEFAULTS["stream"]["close_timeout_seconds"] == 5.0

    features = RuntimeFeatures(defaults={
        "task": {"model_refresh_interval_seconds": 2.5},
        "stream": {"close_timeout_seconds": 2.0},
    })
    async with (
        Runtime.open("configured", storage=PersistenceStorage.in_memory(), features=features) as configured,
        Runtime.open("unconfigured", storage=PersistenceStorage.in_memory()) as unconfigured,
        TaskEngine.open(
            storage=PersistenceStorage.in_memory(), namespace="standalone",
            model_refresh_interval_seconds=MISSING, observation_close_timeout_seconds=MISSING,
            stream_reconnect_attempts=MISSING,
        ) as standalone,
    ):
        configured_engine = await configured.tasks.create()
        assert configured_engine.model_refresh_interval_seconds == 2.5
        assert configured_engine.observation_close_timeout_seconds == 2.0

        for engine in (await unconfigured.tasks.create(), standalone):
            assert engine.model_refresh_interval_seconds == DEFAULTS["task"]["model_refresh_interval_seconds"]
            assert engine.observation_close_timeout_seconds == DEFAULTS["stream"]["close_timeout_seconds"]
