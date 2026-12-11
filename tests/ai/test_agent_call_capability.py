#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone Agent admission keeps caller intent separate from prepared input."""

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart

from linktools.ai.capability import AgentCallCapability
from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features


@pytest.mark.asyncio
async def test_agent_call_prepares_fresh_input_but_not_an_admitted_replay():
    calls = []
    model_inputs = []

    def prepare(principal, agent_id, prompt):
        calls.append((principal, agent_id, prompt))
        return "prepared input"

    async def model(messages, _info):
        model_inputs.extend(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        return ModelResponse(parts=[TextPart("done")])

    features = RuntimeFeatures("agent-call")
    features.capability(AgentCallCapability(prepare), id="prepare-input", revision=1, scope="agent")
    features.agent("default", allow_tools=())
    features = model_features(_Models(_UsageFunctionModel(model)), features)
    async with Persistence.open("agent-call", storage=PersistenceStorage.in_memory()) as persistence:
        async with Runtime.open(persistence=persistence, features=features) as runtime:
            agent = runtime.agents.get()
            execution = await agent.start("caller input", idempotency_key="once")
            result = (await execution.wait(timeout_seconds=10)).result
            assert result.status is ExecutionStatus.SUCCEEDED
            replay = await agent.start("caller input", idempotency_key="once")
            assert replay.execution_id == execution.execution_id
            with pytest.raises(AIError) as conflict:
                await agent.start("prepared input", idempotency_key="once")
            assert conflict.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
            stored = await persistence.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
            assert stored.stored_user_input.payload == stored.stored_user_input.payload.inline_text("prepared input")
            assert calls == [(runtime.default_principal, "default", "caller input")]
            assert model_inputs == ["prepared input"]


@pytest.mark.asyncio
async def test_agent_call_after_authorization_and_before_validation():
    from linktools.ai.core import AuthorizationAction, TenantAuthorizationPolicy

    calls = []

    class Policy(TenantAuthorizationPolicy):
        allow_run = False

        async def authorize(self, principal, action, resource):
            await super().authorize(principal, action, resource)
            if action is AuthorizationAction.EXECUTION_RUN and not self.allow_run:
                raise AIError(ErrorCode.AUTHORIZATION_DENIED)

    def prepare(_principal, _agent_id, prompt):
        calls.append(prompt)
        return []

    async def model(_messages, _info):
        pytest.fail("a rejected or malformed admission must not dispatch")

    features = RuntimeFeatures("agent-call-rejected")
    features.capability(AgentCallCapability(prepare), id="prepare-input", revision=1, scope="agent")
    features.agent("default", allow_tools=())
    features = model_features(_Models(_UsageFunctionModel(model)), features)
    policy = Policy()
    async with Persistence.open("agent-call-rejected", storage=PersistenceStorage.in_memory()) as persistence:
        async with Runtime.open(persistence=persistence, features=features, authorization=policy) as runtime:
            agent = runtime.agents.get()
            with pytest.raises(AIError) as denied:
                await agent.start("caller input", idempotency_key="retry")
            assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED
            assert calls == []
            policy.allow_run = True
            with pytest.raises(AIError) as invalid:
                await agent.start("caller input", idempotency_key="retry")
            assert invalid.value.code is ErrorCode.REQUEST_FIELD_INVALID
            assert calls == ["caller input"]
            assert await persistence.execution.idempotency.get("execution.run", "retry", tenant_id=runtime.tenant_id) is None


def test_agent_call_requires_agent_scope() -> None:
    features = RuntimeFeatures("agent-call")
    with pytest.raises(AIError) as error:
        features.capability(AgentCallCapability(lambda _principal, _agent, prompt: prompt),
                            id="prepare-input", revision=1, scope="runtime")
    assert error.value.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller", "prepared"), (("caller", ["prepared", "parts"]), (["caller", "parts"], "prepared")))
@pytest.mark.parametrize("checkpoints", (False, True))
async def test_session_agent_call_keeps_caller_intent_and_persists_prepared_input(tmp_path, caller, prepared, checkpoints):
    import asyncio

    from linktools.ai.capability import SessionCapability
    from linktools.ai.core import AuthorizationAction

    from ._sqlite_compat_probe import Authorization

    class Policy(Authorization):
        allow_execution = False

        async def authorize(self, principal, action, resource):
            await super().authorize(principal, action, resource)
            if action is AuthorizationAction.EXECUTION_RUN and not self.allow_execution:
                raise AIError(ErrorCode.AUTHORIZATION_DENIED)

    policy = Policy()
    calls = []
    sent = []
    release = asyncio.Event()

    def prepare(principal, agent_id, prompt):
        calls.append((principal, agent_id, prompt))
        return prepared

    async def model(messages, _info):
        sent.extend(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        await release.wait()
        return ModelResponse(parts=[TextPart("done")])

    features = RuntimeFeatures("session-agent-call")
    features.capability(SessionCapability(checkpoints=checkpoints), scope="runtime")
    features.capability(AgentCallCapability(prepare), id="prepare-input", scope="agent")
    features.agent("default", allow_tools=())
    features = model_features(_Models(_UsageFunctionModel(model)), features)
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")

    async with Persistence.open("session-agent-call", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=policy,
    ) as runtime:
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        with pytest.raises(AIError) as denied:
            await runtime.sessions.start_turn("session", caller, agent="default", principal=principal,
                                              idempotency_key="once")
        assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED and calls == []
        assert await persistence.session_turns.find_request("session", "once") is None
        policy.allow_execution = True
        turn = await runtime.sessions.start_turn("session", caller, agent="default", principal=principal,
                                                 idempotency_key="once")
        try:
            active_replay = await runtime.sessions.start_turn("session", caller, agent="default", principal=principal,
                                                              idempotency_key="once")
            assert active_replay.key.turn_id == turn.key.turn_id and len(calls) == 1
        finally:
            release.set()
        assert (await turn.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
        turn_id = turn.key.turn_id
        request = (await persistence.session_turns.find_request("session", "once"))["request_json"]
        if isinstance(prepared, str):
            assert request["prompt"] == prepared
        else:
            assert request["prompt"] == "" and "input" in request

    async with Persistence.open("session-agent-call", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features, authorization=policy,
    ) as runtime:
        replay = await runtime.sessions.start_turn("session", caller, agent="default", principal=principal,
                                                   idempotency_key="once")
        assert replay.key.turn_id == turn_id
        assert (await replay.wait_final(timeout_seconds=10)).status is ExecutionStatus.SUCCEEDED
        with pytest.raises(AIError) as mismatch:
            await runtime.sessions.start_turn("session", prepared, agent="default", principal=principal,
                                              idempotency_key="once")
        assert mismatch.value.code is ErrorCode.IDEMPOTENCY_CONFLICT

    assert calls == [(principal, "default", caller if isinstance(caller, str) else tuple(caller))]
    assert sent == [prepared if isinstance(prepared, str) else tuple(prepared)]


@pytest.mark.asyncio
async def test_unattached_task_agent_call_keeps_graph_input_original_and_replays_without_adapting(tmp_path):
    from linktools.ai.core import TenantAuthorizationPolicy
    from linktools.ai.inputs import AgentTaskInput, InputCaptures
    from linktools.ai.task import Task, TaskGraph, TaskNode, TaskStatus
    from linktools.ai.task.engine import TaskEngine

    calls = []
    sent = []

    def prepare(principal, agent_id, prompt):
        calls.append((principal, agent_id, prompt))
        return "prepared task input"

    async def model(messages, _info):
        sent.extend(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        return ModelResponse(parts=[TextPart("done")])

    features = RuntimeFeatures("graph-agent-call")
    features.capability(AgentCallCapability(prepare), id="prepare-input", scope="agent")
    features.agent("default", allow_tools=())
    features = model_features(_Models(_UsageFunctionModel(model)), features)
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")

    async with Persistence.open("graph-agent-call", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features,
    ) as runtime, TaskEngine.open(persistence=persistence) as engine:
        principal = runtime.default_principal
        task = Task.from_agent("answer", runtime.agents.get())
        definition = TaskGraph("graph-agent-call", (TaskNode("node", task=task, input=AgentTaskInput("original task input")),))
        graph = await engine.with_definitions(task).start(definition, principal=principal, idempotency_key="once")
        result = await graph.wait(timeout_seconds=10)
        assert result.result.status is TaskStatus.SUCCEEDED
        execution_id = (await graph.execution("node")).execution_id
        record = await persistence.execution.executions.get(execution_id, tenant_id=principal.tenant_id)
        assert record is not None and record.requires_task_invocation_capture
        assert record.stored_user_input.payload.decode() == "prepared task input"
        snapshot = await graph.state(include_content=True)
        assert AgentTaskInput.from_mapping(snapshot.nodes[0].input).prompt == "original task input"
        captures = InputCaptures.from_persistence(
            persistence, authorization=TenantAuthorizationPolicy(), execution=runtime.executions,
        )
        graph_id, frozen_node = await captures.read_invocation_node(execution_id, principal=principal)
        assert graph_id == definition.graph_id and frozen_node.node_id == "node"
        assert AgentTaskInput.from_mapping(frozen_node.input).prompt == "original task input"

    async with Persistence.open("graph-agent-call", storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features,
    ) as runtime, TaskEngine.open(persistence=persistence) as engine:
        task = Task.from_agent("answer", runtime.agents.get())
        replay = await engine.with_definitions(task).start(definition, principal=principal, idempotency_key="once")
        assert (await replay.wait(timeout_seconds=10)).result.status is TaskStatus.SUCCEEDED
        assert (await replay.execution("node")).execution_id == execution_id
        altered = TaskGraph(definition.graph_id, (TaskNode("node", task=task, input=AgentTaskInput("prepared task input")),))
        with pytest.raises(AIError) as mismatch:
            await engine.with_definitions(task).start(altered, principal=principal, idempotency_key="once")
        assert mismatch.value.code is ErrorCode.IDEMPOTENCY_CONFLICT

    assert calls == [(principal, "default", "original task input")]
    assert sent == ["prepared task input"]
