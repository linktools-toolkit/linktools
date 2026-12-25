#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent requests retain one canonical admission identity."""

from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from pydantic_ai.messages import ModelRequest, StructuredContent, TextContent, UserPromptPart

from linktools.ai.asset import AssetKey, AssetVersionRef
from linktools.ai.core import (AuthorizationAction, ExecutionLineageKind, ExecutionStatus, IdempotencyStatus, Principal, PromptLimits, RunBudget,
                               PersistenceDomain,
                               ResourceKind, WorkspaceFileInput)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import (ExecutionHandle, ExecutionInputContext, ExecutionRecord, ExecutionRequest, ExecutionStartClaim,
                                    ForkExecutionRequest, IdempotencyRecord, RetryExecutionRequest, RuntimePayloadRef, StoredUserInput)
from linktools.ai.inputs import ExecutionInputMaterializer, encode_user_content
from linktools.ai.model import ModelBinding, create_model_binding
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime._execution import DefaultExecutionService, ExecutionStartIdentity, _request_digest
from linktools.ai.storage import StorageEntryRevision, StoredPayload

from .persistence.test_execution_start_service import _Launcher, _binding, _request, _service
from .test_history_projection_conformance import _record
from .test_mixed_pending_admission import _start, _writers
from . import test_mixed_pending_admission as pending_fixture
from .test_pending_coordination import _ObservedCache, _claim, _helper

_PRINCIPAL = Principal("owner", "tenant", "service")


def _structured(value: int = 1, tag: str = "state") -> StructuredContent:
    return StructuredContent({"count": value}, content="fixed rendering", tag=tag)


def _digest(request: ExecutionRequest, binding_digest: str) -> str:
    return _request_digest(
        request, binding_digest, session_id=None, previous_execution_id=None,
        fork_base_execution_id=None, parent_execution_id=None, root_execution_id=None,
        parent_invocation_id=None, lineage_kind=ExecutionLineageKind.RUN,
    )


class _ClaimingLauncher(_Launcher):
    async def prepare_start(
        self, request: ExecutionRequest, execution: ExecutionRecord, identity: ExecutionStartIdentity,
    ) -> ExecutionRecord:
        return await self._repository.claim_start(ExecutionStartClaim(
            execution.execution_id, execution.revision, execution.event_seq,
            identity.scope, identity.idempotency_key, identity.request_digest,
            execution.created_at,
        ))


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", (_structured(2), _structured(tag="other")))
async def test_new_agent_requests_bind_complete_structured_content(changed: StructuredContent) -> None:
    async with Persistence.open("structured-agent", storage=PersistenceStorage.in_memory(), tenant_id="tenant") as state:
        backend = _ClaimingLauncher(state.execution.executions)
        service = _service(state, backend=backend)
        request = replace(_request("placeholder", _PRINCIPAL, "same"), user_prompt=(_structured(),))
        binding = _binding()
        first = await service.start(binding.binding_digest, request)
        assert await service.start(binding.binding_digest, request) == first
        assert await service.resolve_existing(binding.binding_digest, request) == first
        for action in (service.start, service.resolve_existing):
            with pytest.raises(AIError) as caught:
                await action(binding.binding_digest, replace(request, user_prompt=(changed,)))
            assert caught.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
        identity = await state.execution.idempotency.get(
            "execution.run", "same", tenant_id="tenant",
        )
        assert identity.request_digest == _digest(request, binding.binding_digest)
        assert backend.calls == 1


@pytest.mark.asyncio
async def test_agent_does_not_launch_concurrent_different_request(monkeypatch: pytest.MonkeyPatch) -> None:
    async with Persistence.open("identity-race", storage=PersistenceStorage.in_memory(), tenant_id="tenant") as state:
        backend = _ClaimingLauncher(state.execution.executions)
        service = _service(state, backend=backend)
        binding = _binding()
        request = replace(_request("placeholder", _PRINCIPAL, "same"), user_prompt=(_structured(),))
        old_request = replace(request, user_prompt=(TextContent("fixed rendering"),))
        reserve = state.execution.executions.reserve_start
        inserted = False

        async def race(proposed, **kwargs):
            nonlocal inserted
            if not inserted:
                inserted = True
                winner = replace(
                    proposed,
                    execution=replace(proposed.execution, execution_id="different-winner", root_execution_id="different-winner",
                                      stored_user_input=StoredUserInput("user-content-v1", StoredPayload.inline_json(
                                          encode_user_content(old_request.user_prompt)))),
                    idempotency=replace(proposed.idempotency, resource_id="different-winner",
                                        request_digest=_digest(old_request, binding.binding_digest)),
                )
                await reserve(winner)
            return await reserve(proposed, **kwargs)

        monkeypatch.setattr(state.execution.executions, "reserve_start", race)
        with pytest.raises(AIError) as caught:
            await service.start(binding.binding_digest, request)
        assert caught.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
        assert backend.calls == 0
        owner = await state.execution.idempotency.get("execution.run", "same", tenant_id="tenant")
        assert owner.resource_id == "different-winner"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_file", (False, True))
async def test_local_and_remote_pending_replay_use_canonical_request(
    with_file: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if with_file:
        def file_model(*, api: str, model: str) -> ModelBinding:
            return create_model_binding(api=api, model=model, input_types=("mime:text/plain",))
        monkeypatch.setattr(pending_fixture, "create_model_binding", file_model)

    class OnceReadableInput:
        def __init__(self) -> None:
            self.reads = 0

        async def canonicalize_path(self, path: str) -> str:
            return path

        async def read_bytes(self, path: str, *, max_bytes: int | None = None) -> bytes:
            self.reads += 1
            if self.reads > 1:
                raise FileNotFoundError(path)
            return b"accepted input"

        async def close(self) -> None:
            pass

    sources = (OnceReadableInput(), OnceReadableInput())
    async with _writers() as (_state, pending, remote):
        if with_file:
            for service, source in zip((pending, remote), sources):
                service._input_materializer = ExecutionInputMaterializer(source, PromptLimits())
        async def start(request, reservation, session, coordination):
            turn, created = pending._runtime_bridge.pending_turns.admit("tenant", reservation, session,
                                                                        now=reservation.execution.created_at)
            assert created
            await pending._runtime_bridge.pending_turns.coordination.publish(
                turn.execution, coordination,
            )
            return turn.execution.execution_id

        pending._runtime_bridge.pending_start = start
        attachments = (WorkspaceFileInput("input.txt"),) if with_file else ()
        first = await _start(pending, prompt=(_structured(), *attachments))
        assert await _start(pending, prompt=(_structured(), *attachments)) == first
        assert await _start(remote, prompt=(_structured(), *attachments)) == first
        assert remote.runtime_backend().calls == 0
        assert [source.reads for source in sources] == ([1, 1] if with_file else [0, 0])


@pytest.mark.asyncio
async def test_pending_projection_requires_live_owner() -> None:
    cache = _ObservedCache()
    helper = _helper(cache)
    owned = await _claim(helper)
    record = _record(ExecutionStatus.STARTED, 1)
    await helper.publish(record, owned)
    assert await helper.read_request_execution("request", tenant_id="tenant") == record
    await cache.delete(cache.record_key())
    with pytest.raises(AIError) as caught:
        await helper.read_request_execution("request", tenant_id="tenant")
    assert caught.value.code is ErrorCode.EXECUTION_START_UNKNOWN
    await cache.release_turn(owned.lease)
    assert await helper.read_request_execution("request", tenant_id="tenant") is None


@pytest.mark.asyncio
async def test_canonical_failure_receipt_preserves_error_without_execution_payload() -> None:
    async with Persistence.open("canonical-failure", storage=PersistenceStorage.in_memory(), tenant_id="tenant") as state:
        backend = _ClaimingLauncher(state.execution.executions)
        service = _service(state, backend=backend)
        binding = _binding()
        request = replace(_request("placeholder", _PRINCIPAL, "same"), user_prompt=(_structured(),))
        now = datetime.now(timezone.utc)
        owner = IdempotencyRecord(
            "execution.run", "same", _digest(request, binding.binding_digest),
            ResourceKind.EXECUTION, "missing-execution", IdempotencyStatus.FAILED, None,
            ErrorCode.EXECUTION_START_PERSISTENCE_FAILED.value, now, now,
        )
        await state.execution.idempotency.reserve(owner)
        with pytest.raises(AIError) as caught:
            await service.start(binding.binding_digest, request)
        assert caught.value.code is ErrorCode.EXECUTION_START_PERSISTENCE_FAILED
        assert backend.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ("retry", "retry-imported", "fork", "fork-budget", "fork-imported"))
async def test_derived_execution_preserves_inherited_request_and_distinct_lineage(route: str) -> None:
    service = object.__new__(DefaultExecutionService)
    retry = route.startswith("retry")
    imported = route.endswith("imported")
    context = ExecutionInputContext.from_messages((ModelRequest(parts=[UserPromptPart("accepted context")]),))
    reference = RuntimePayloadRef(StoredPayload.inline_json(context.to_payload()), PersistenceDomain.EXECUTION)
    fixture = AssetVersionRef(AssetKey("tool-response", "fixture"), "layer", StorageEntryRevision(1), "a" * 64, 42)
    previous = replace(
        _record(ExecutionStatus.STARTED, 1),
        session_id=None if imported else "session", root_execution_id="root", previous_execution_id="older",
        fork_base_execution_id="base", lineage_kind=ExecutionLineageKind.FORK, mode="plan", planning=True,
        thinking="high", memory_scope="inherited-memory", conversation_agent_run_id="conversation",
        correlation={"retained": 4, "override": "old"}, budget_scope_id="inherited-budget",
        input_context=reference if imported else None, context_imported=imported,
        tool_response_ref=fixture if imported else None, tool_effects="read_only",
        session_context="all" if imported else "current_turn",
    )
    budget = RunBudget(model_requests=3) if route == "fork-budget" else None
    principal = Principal("current-owner", "tenant", "user")
    fields = {
        "user_prompt": "new prompt", "principal": principal, "idempotency_key": "derived",
        "correlation": {"override": "new", "new": 9}, "files": ("fixture.txt",),
    }
    request = RetryExecutionRequest(**fields) if retry else ForkExecutionRequest(**fields, budget=budget)
    trace = Mock()
    service.load_authorized = AsyncMock(return_value=previous)
    service._binding = AsyncMock()
    service._start = AsyncMock(return_value=ExecutionHandle("derived"))
    load = AsyncMock(return_value=context)
    service._context_archive = SimpleNamespace(load=load)
    for name, method in (("read", service.load_authorized), ("binding", service._binding),
                         ("context", load), ("start", service._start)):
        trace.attach_mock(method, name)

    operation = service.retry if retry else service.fork
    assert await operation(previous.execution_id, request) == ExecutionHandle("derived")
    accepted_context = context if retry and imported else None
    expected = ExecutionRequest(
        user_prompt=request.user_prompt, principal=principal, idempotency_key=request.idempotency_key,
        memory_scope=None if accepted_context is not None else previous.memory_scope,
        mode=previous.mode, planning=previous.planning, thinking=previous.thinking,
        correlation={"retained": 4, "override": "new", "new": 9}, files=request.files,
        input_context=accepted_context, budget=budget, tool_response_ref=previous.tool_response_ref,
        tool_effects=previous.tool_effects, session_context=previous.session_context,
    )
    start_arguments = {
        "session_id": previous.session_id, "parent_execution_id": previous.parent_execution_id,
        "root_execution_id": previous.root_execution_id, "scope": "execution.retry" if retry else "execution.fork",
        "previous_execution_id": previous.execution_id,
        "lineage_kind": ExecutionLineageKind.RETRY if retry else ExecutionLineageKind.FORK,
        "fork_base_execution_id": previous.fork_base_execution_id if retry else previous.execution_id,
        "binding_contract": previous.binding, "budget_scope_id": previous.budget_scope_id if budget is None else None,
    }
    if retry:
        start_arguments["conversation_agent_run_id"] = previous.conversation_agent_run_id
    expected_calls = [
        call.read(previous.execution_id, principal, AuthorizationAction.EXECUTION_READ),
        call.binding(previous.binding_digest, previous.binding),
    ]
    if retry and imported:
        expected_calls.append(call.context(previous.input_context))
    expected_calls.append(call.start(previous.binding_digest, expected, **start_arguments))
    assert trace.mock_calls == expected_calls
    assert service._start.call_args.args[1].resolved_binding is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route,code", (
    ("retry", ErrorCode.RUNTIME_DEPENDENCY_NOT_READY),
    ("fork", ErrorCode.CAPABILITY_REQUIRED_MISSING),
))
async def test_derived_execution_preserves_missing_context_or_conversation_rejection(route: str, code: ErrorCode) -> None:
    service = object.__new__(DefaultExecutionService)
    previous = _record(ExecutionStatus.STARTED, 1)
    principal = Principal("owner", "tenant")
    if route == "retry":
        context = ExecutionInputContext.from_messages(())
        previous = replace(previous, context_imported=True,
                           input_context=RuntimePayloadRef(StoredPayload.inline_json(context.to_payload()), PersistenceDomain.EXECUTION))
        request = RetryExecutionRequest("prompt", principal, "retry")
    else:
        previous = replace(previous, conversation=False)
        request = ForkExecutionRequest("prompt", principal, "fork")
    service.load_authorized = AsyncMock(return_value=previous)
    service._binding = AsyncMock()
    service._context_archive = None
    service._start = AsyncMock()
    with pytest.raises(AIError) as caught:
        await (service.retry if route == "retry" else service.fork)(previous.execution_id, request)
    assert caught.value.code is code
    service.load_authorized.assert_awaited_once_with(previous.execution_id, principal, AuthorizationAction.EXECUTION_READ)
    assert service._binding.await_count == (1 if route == "retry" else 0)
    service._start.assert_not_awaited()
