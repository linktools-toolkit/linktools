#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from linktools.ai.persistence import Persistence
"""Explicit optional features and core durability regression tests."""
from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import model_features

from ._runtime_test_helpers import workspace_features
import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import CompletedStreamedResponse, Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings

from linktools.ai.capability import AgentContext
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.core import ExecutionStatus, JsonValue, TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.capability import TraceCapability
from pydantic_ai_harness.step_persistence import StepPersistence
from tests.ai._runtime_test_helpers import native_checkpoint
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import PersistenceStorage, PersistencePlan
from linktools.ai.storage import StorageRoute
from linktools.ai.storage import InMemoryCacheBackend, InMemoryStreamBackend
from linktools.ai.core import CommitPolicy
from linktools.ai.storage._database import SqlStorageContext


class _FeatureFunctionModel(FunctionModel):
    @asynccontextmanager
    async def request_stream(self, messages: list[ModelMessage], model_settings: ModelSettings | None,
                             model_request_parameters: ModelRequestParameters,
                             run_context: object | None = None) -> AsyncIterator[StreamedResponse]:
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters, replay_events=True)


class _FeatureModels:
    route_id = "default"
    provider = "test"
    model_identity = "test:explicit-features"
    contract: dict[str, JsonValue] = {"provider": "test", "model": "explicit-features"}

    def __init__(self, model: Model | None = None) -> None:
        self.model = model or TestModel(custom_output_text="done")

    def materialize(self) -> Model:
        return self.model


def _definitions() -> RuntimeFeatures:
    features = RuntimeFeatures("agents")
    features.agent("default", model="default", allow_tools=())
    return features


def _features(*capabilities, retain_history=False, execution_commit=CommitPolicy.sync()) -> RuntimeFeatures:
    features = configure_execution(_definitions(), retain_history=retain_history, commit=execution_commit)
    for capability in capabilities:
        features.capability(capability, scope="runtime")
    return features


@pytest.mark.asyncio
@pytest.mark.parametrize("split_storage", (False, True))
async def test_minimal_runtime_supports_sessions_without_retained_model_context(tmp_path: Path, split_storage: bool):
    storage = (PersistenceStorage(PersistencePlan(
        conversation=StorageRoute.sqlite(tmp_path / "conversation.db"),
        execution=StorageRoute.sqlite(tmp_path / "execution.db"),
    )) if split_storage else PersistenceStorage.in_memory())
    class HostAuthorization(TenantAuthorizationPolicy):
        """Explicitly authorize the SQL session API on this test host."""

    async with Persistence.open("minimal", storage=storage) as persistence:
        if split_storage:
            async with Runtime.open(
                persistence=persistence, features=model_features(_FeatureModels(), _definitions()),
            ) as runtime:
                with pytest.raises(AIError) as unauthenticated:
                    await runtime.agents.get().create_session("session")
                assert unauthenticated.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
                assert unauthenticated.value.safe_details["reason"] == "turn_session_authorization_not_configured"
            async with Runtime.open(
                persistence=persistence, features=model_features(_FeatureModels(), _definitions()),
                authorization=HostAuthorization(),
            ) as runtime:
                agent = runtime.agents.get()
                principal = runtime.default_principal
                await agent.create_session("session", principal=principal)
                turn = await runtime.sessions.start_turn(
                    "session", "question", principal=principal, agent=agent, idempotency_key="question",
                )
                result = await turn.wait_final(timeout_seconds=5)
                assert result.status is ExecutionStatus.SUCCEEDED
                assert result.view["output"] == {"text": "done"}
                assert await persistence.execution.executions.get(turn.key.turn_id, tenant_id=runtime.tenant_id) is None
                assert not (await runtime.history.turn_trace("session", turn.key.turn_id, principal=principal)).items
            return
        async with Runtime.open(
            persistence=persistence, features=model_features(_FeatureModels(), _definitions()),
        ) as runtime:
            session = await runtime.agents.get().create_session("session")
            execution = await session.start("question")
            assert (await execution.wait(timeout_seconds=5)).result.status is ExecutionStatus.SUCCEEDED
            record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
            assert record is not None
            assert not record.conversation and not record.restart_checkpoints and not record.durable_trace
            with pytest.raises(AIError) as missing:
                await execution.fork("fork")
            assert missing.value.code is ErrorCode.CAPABILITY_REQUIRED_MISSING


@pytest.mark.asyncio
# Isolate each admission precondition instead of multiplying independent
# rejection reasons. A complete coordinator is needed to exercise either
# evidence veto; absent/unsupported coordination already prevents pending mode.
@pytest.mark.parametrize(("evidence", "cache_kind"), (
    ("none", "none"),
    ("none", "unsupported"),
    ("none", "full"),
    ("checkpoint", "full"),
    ("trace", "full"),
))
async def test_execution_pending_requires_complete_coordination(tmp_path, monkeypatch, cache_kind, evidence):
    entered, release = asyncio.Event(), asyncio.Event()
    async def model(messages, info):
        entered.set()
        await release.wait()
        return ModelResponse(parts=[TextPart("done")])
    cache = InMemoryCacheBackend(max_bytes=2**20) if cache_kind == "full" else InMemoryStreamBackend(max_bytes=2**20) if cache_kind == "unsupported" else None
    features = _features()
    configure_execution(features, retain_history=True, commit=CommitPolicy.terminal())
    if evidence != "none":
        features.capability(native_checkpoint() if evidence == "checkpoint" else TraceCapability(), scope="runtime")
    storage = PersistenceStorage.sqlite(tmp_path / "state.db", cache=cache if cache_kind == "full" else None, coordination=cache)
    async with Persistence.open('pending', storage=storage) as persistence_108, Runtime.open(persistence=persistence_108, features=model_features(_FeatureModels(_FeatureFunctionModel(model)), features)) as runtime:
        agent = runtime.agents.get()
        writes = []
        cleanups = []
        original = SqlStorageContext.run_mutation
        async def count(context, callback, **kwargs):
            result = await original(context, callback, **kwargs)
            domain = kwargs.get("domain")
            (cleanups if domain == "native.content_cleanup" else writes).append(domain)
            return result
        monkeypatch.setattr(SqlStorageContext, "run_mutation", count)
        execution = await agent.start("question", idempotency_key="turn")
        await asyncio.wait_for(entered.wait(), 5)
        pending = cache_kind == "full" and evidence == "none"
        try:
            record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
            assert (record is None) == pending
            if pending:
                assert writes == cleanups == []
        finally:
            release.set()
        assert (await execution.wait(timeout_seconds=5)).result.status is ExecutionStatus.SUCCEEDED
        assert len(writes) == 1 if pending else len(writes) > 1
        assert len(cleanups) <= len(writes)
        total = (len(writes), len(cleanups))
        replay = await agent.start("question", idempotency_key="turn")
        assert replay.execution_id == execution.execution_id and (len(writes), len(cleanups)) == total


@pytest.mark.asyncio
async def test_no_optional_features_preserves_required_deferred_frontier(tmp_path):
    from linktools.ai.core import ApprovalStatus
    from linktools.ai.persistence.contracts import ExecutionRecoveryState
    from linktools.ai.workspace import Workspace, WorkspacePolicy, ToolPermissionPolicy
    workspace = Workspace.load(tmp_path, policy=WorkspacePolicy(tool_permissions=ToolPermissionPolicy(default="ask")))
    features = workspace_features("deferred", workspace=workspace)
    features.agent("default", model="default", allow_tools=("read_file",))
    storage = PersistenceStorage.sqlite(tmp_path / "state.db")
    async with Persistence.open('deferred', storage=storage) as persistence_143, Runtime.open(persistence=persistence_143, features=model_features(_FeatureModels(TestModel(call_tools=['read_file'])), features)) as runtime:
        execution = await runtime.agents.get().start("read a file")
        async def wait_for_deferred():
            while True:
                record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
                if record and record.status is ExecutionStatus.WAITING_DEFERRED:
                    return record
                await asyncio.sleep(.01)

        record = await asyncio.wait_for(wait_for_deferred(), timeout=5)
        assert not record.conversation and not record.restart_checkpoints and not record.durable_trace
        checkpoint = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
        assert checkpoint is not None and checkpoint.recovery_state is ExecutionRecoveryState.WAITING
        assert checkpoint.recovery.pending_tools is not None
        approvals = await runtime._state.checkpoint.approvals.list_pending(execution.execution_id, tenant_id=runtime.tenant_id)
        assert len(approvals) == 1 and approvals[0].status is ApprovalStatus.PENDING


@pytest.mark.asyncio
@pytest.mark.parametrize("feature_type", (StepPersistence, TraceCapability))
async def test_native_type_requirement_survives_binding(feature_type):
    from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
    observed = []
    class RequiresFeature(AbstractCapability):
        id = "test.requires-runtime-feature"
        def get_ordering(self):
            return CapabilityOrdering(requires=[feature_type], wraps=[feature_type])
        async def before_run(self, ctx):
            observed.append(ctx.deps.execution_id)
    template = feature_type()
    async with Persistence.open('ordering', storage=PersistenceStorage.in_memory()) as persistence_173, Runtime.open(persistence=persistence_173, features=model_features(_FeatureModels(), _features(template, RequiresFeature()))) as runtime:
        execution = await runtime.agents.get().start("question")
        assert (await execution.wait(timeout_seconds=5)).result.status is ExecutionStatus.SUCCEEDED
        assert observed == [execution.execution_id]


@pytest.mark.asyncio
@pytest.mark.parametrize('effect_policy', ('none', 'replay_safe', 'non_replay_safe'))
async def test_actual_effect_promotes_before_invocation_but_read_only_tool_stays_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effect_policy: str,
) -> None:
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart
    calls = []
    cache = InMemoryCacheBackend(max_bytes=2**20)
    state = PersistenceStorage.sqlite(tmp_path / 'state.db', cache=cache, coordination=cache)
    owner = {}
    async def lookup(context: AgentContext[None]) -> str:
        record = await runtime._state.execution.executions.get(context.execution_id, tenant_id=context.principal.tenant_id)
        calls.append(record)
        return 'value'
    async def model(messages, info):
        if not any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            assert await runtime._state.execution.executions.get(owner['execution'], tenant_id=owner['tenant']) is None
            return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='lookup-call')])
        return ModelResponse(parts=[TextPart('answer')])
    group = RuntimeFeatures('tool-pending', defaults={"execution": {"retain_history": True}}, execution_commit=CommitPolicy.terminal())
    group.tool(lookup, effect_policy=effect_policy)
    group.agent('default', model='default', allow_tools=('lookup',))
    async with Persistence.open('pending-tool', storage=state) as persistence_203, Runtime.open(persistence=persistence_203, features=model_features(_FeatureModels(_FeatureFunctionModel(model)), group)) as runtime:
        agent = runtime.agents.get()
        original = SqlStorageContext.run_mutation
        commits = []
        cleanups = []
        async def count(context, callback, **kwargs):
            result = await original(context, callback, **kwargs)
            domain = kwargs.get("domain")
            (cleanups if domain == "native.content_cleanup" else commits).append(domain)
            return result
        monkeypatch.setattr(SqlStorageContext, 'run_mutation', count)
        execution = await agent.start('question')
        owner.update(execution=execution.execution_id, tenant=runtime.tenant_id)
        assert (await execution.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
        assert len(calls) == 1
        if effect_policy != 'non_replay_safe':
            assert calls == [None]
            assert len(commits) == 1
            assert len(cleanups) <= 1
        else:
            assert calls[0] is not None and calls[0].status is ExecutionStatus.STARTED
            assert len(commits) > 1
            assert len(cleanups) <= len(commits)


@pytest.mark.asyncio
async def test_pending_execution_cancel_promotes_and_quiesces_before_cancelled(tmp_path: Path) -> None:
    entered = asyncio.Event()
    stopped = asyncio.Event()
    async def model(messages, info):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
    cache = InMemoryCacheBackend(max_bytes=2**20)
    group = RuntimeFeatures('cancel-pending', defaults={"execution": {"retain_history": True}}, execution_commit=CommitPolicy.terminal())
    group.agent('default', model='default', allow_tools=())
    state = PersistenceStorage.sqlite(tmp_path / 'state.db', cache=cache, coordination=cache)
    async with Persistence.open('pending-cancel', storage=state) as persistence_239, Runtime.open(persistence=persistence_239, features=model_features(_FeatureModels(_FeatureFunctionModel(model)), group)) as runtime:
        agent = runtime.agents.get()
        execution = await agent.start('question')
        await asyncio.wait_for(entered.wait(), 5)
        assert await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id) is None
        await execution.cancel()
        assert stopped.is_set()
        result = (await execution.wait(timeout_seconds=5)).result
        assert result.status is ExecutionStatus.CANCELLED
        record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
        assert record is not None and record.status is ExecutionStatus.CANCELLED


@pytest.mark.asyncio
async def test_cached_lost_ack_reconciles_without_replay(tmp_path, monkeypatch):
    cache = InMemoryCacheBackend(max_bytes=2**20)
    storage = PersistenceStorage.sqlite(tmp_path / "state.db", cache=cache, coordination=cache)
    calls = []
    async def model(messages, info):
        calls.append(messages)
        return ModelResponse(parts=[TextPart("done")])
    async with Persistence.open('lost-ack', storage=storage) as persistence_260, Runtime.open(persistence=persistence_260, features=model_features(_FeatureModels(_FeatureFunctionModel(model)), _features(retain_history=True, execution_commit=CommitPolicy.terminal()))) as runtime:
        agent = runtime.agents.get()
        original = SqlStorageContext.run_mutation
        writes = []
        async def lose_ack(context, callback, **kwargs):
            result = await original(context, callback, **kwargs)
            writes.append(result)
            if len(writes) == 1:
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})
            return result
        monkeypatch.setattr(SqlStorageContext, "run_mutation", lose_ack)
        execution = await agent.start("question", idempotency_key="turn")
        assert (await execution.wait(timeout_seconds=5)).result.status is ExecutionStatus.SUCCEEDED
        replay = await agent.start("question", idempotency_key="turn")
        assert replay.execution_id == execution.execution_id
        assert len(calls) == len(writes) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("source_conversation", (False, True))
async def test_fork_uses_stored_conversation_promise_and_actual_history(tmp_path, source_conversation):
    database = tmp_path / "state.db"
    messages_seen = []
    async def model(messages, info):
        messages_seen.append(messages)
        return ModelResponse(parts=[TextPart("done")])
    features = (_features(retain_history=True) if source_conversation else _features(TraceCapability()))
    async with Persistence.open('fork-promise', storage=PersistenceStorage.sqlite(database)) as persistence_287, Runtime.open(persistence=persistence_287, features=model_features(_FeatureModels(_FeatureFunctionModel(model)), features)) as runtime:
        source = await runtime.agents.get().start("original input")
        await source.wait(timeout_seconds=5)
        execution_id = source.execution_id
    async with Persistence.open('fork-promise', storage=PersistenceStorage.sqlite(database)) as persistence_291, Runtime.open(persistence=persistence_291, features=model_features(_FeatureModels(_FeatureFunctionModel(model)), _features(retain_history=True))) as runtime:
        source = await runtime.executions.get(execution_id)
        if not source_conversation:
            with pytest.raises(AIError) as missing:
                await source.fork("new input")
            assert missing.value.code is ErrorCode.CAPABILITY_REQUIRED_MISSING
        else:
            fork = await source.fork("new input")
            await fork.wait(timeout_seconds=5)
            prompts = [part.content for message in messages_seen[-1] for part in message.parts if isinstance(part, UserPromptPart)]
            assert prompts == ["original input", "new input"]


@pytest.mark.asyncio
@pytest.mark.parametrize("current_conversation", (False, True))
@pytest.mark.parametrize("stored_guarantee", (False, True))
async def test_handoff_uses_stored_guarantee(monkeypatch, current_conversation, stored_guarantee):
    from linktools.ai.persistence._retention import RuntimeRetentionController
    observed = []
    async def release(self, execution_id, *, tenant_id, terminal_commit=False):
        observed.append(terminal_commit)
        return True
    monkeypatch.setattr(RuntimeRetentionController, "release_execution_handoff", release)
    features = _features(retain_history=True) if current_conversation else _definitions()
    async with Persistence.open('handoff', storage=PersistenceStorage.in_memory()) as persistence_315, Runtime.open(persistence=persistence_315, features=model_features(_FeatureModels(), features)) as runtime:
        assert await runtime._execution_service._release_terminal("terminal", tenant_id=runtime.tenant_id, terminal_commit=stored_guarantee)
        assert observed == [stored_guarantee]


@pytest.mark.asyncio
async def test_borrowed_source_resolves_later_feature_registration():
    features = _features(retain_history=True)
    features.model("default", _FeatureModels())
    captured = features.borrow()
    features.capability(TraceCapability(), scope="runtime")
    storage = PersistenceStorage.in_memory()
    async with Persistence.open('capture', storage=storage) as persistence_327, Runtime.open(persistence=persistence_327, features=captured) as runtime:
        session = await runtime.agents.get().create_session("session")
        execution = await session.start("question")
        await execution.wait(timeout_seconds=5)
        record = await runtime._state.execution.executions.get(execution.execution_id, tenant_id=runtime.tenant_id)
        assert record is not None and record.conversation and record.durable_trace
