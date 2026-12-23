#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retain a terminal child when its parent dies before a complete checkpoint."""

import asyncio
import os
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.capability import AgentContext, AgentResultCapability, AgentResultContext, SessionCapability
from linktools.ai.core import ExecutionStatus, IdempotencyStatus, ToolOperationStatus, canonical_sha256
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model.messages import decode_model_messages
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.turns import SessionTurnKey
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import configure_execution
from .test_canonical_turn_subagents import _model
from .test_session_tool_process_recovery import _HostAuthorization, _append, _expire, _run_until_crash, _send


_NAMESPACE = "native-typed-subagent-result-crash"
_SESSION = "session"
_DELEGATION = "review-child"
_RESULT = "saved analysis"


def _features(root: Path, *, crash: bool, missing: bool) -> RuntimeFeatures:
    class SavedAnalysis(AgentResultCapability[None]):
        id = "saved-analysis"

        async def agent_result(self, result: AgentResultContext):
            _append(root / "projections.log", result.execution_id)
            assert result.status is ExecutionStatus.SUCCEEDED
            if crash:
                os._exit(91)
            path = root / f"{result.execution_id}.txt"
            return {"analysis": path.read_text()} if path.exists() else None

    async def save(context: AgentContext[None]) -> str:
        _append(root / "effects.log", context.execution_id)
        _append(root / f"{context.execution_id}.txt", _RESULT)
        return "saved"

    async def child(messages, _info):
        _append(root / "models.log", "child")
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            assert messages[-1].parts[-1].content == "saved"
            return ModelResponse(parts=[TextPart("child output")])
        return ModelResponse(parts=[ToolCallPart("save", {}, tool_call_id="save-once")])

    async def parent(messages, _info):
        result = messages[-1].parts[-1]
        if isinstance(result, ToolReturnPart):
            _append(root / "models.log", "parent continued")
            assert result.tool_call_id == _DELEGATION
            assert result.content["execution_id"] == (root / "effects.log").read_text().strip()
            assert result.content["status"] == "SUCCEEDED"
            assert result.content["output"] == {"text": "child output"}
            assert result.content["data"] == (None if missing else {"analysis": _RESULT + "\n"})
            return ModelResponse(parts=[TextPart("done")])
        _append(root / "models.log", "parent initial")
        return ModelResponse(parts=[ToolCallPart(
            "delegate_task__reviewer", {"task": "inspect", "entry": "A"}, tool_call_id=_DELEGATION,
        )])

    features = RuntimeFeatures(_NAMESPACE)
    configure_execution(features, retain_history=True)
    features.model("parent", _model("parent", parent))
    features.model("child", _model("child", child))
    features.capability(SessionCapability(checkpoints=True), scope="runtime")
    features.capability(SavedAnalysis(), scope="agent")
    features.tool(save, effect_policy="non_replay_safe")
    features.agent("default", model="parent", allow_subagents=("reviewer",),
                   allow_tools=(), allow_skills=(), allow_capabilities=())
    features.agent("reviewer", model="child", allow_subagents=(),
                   allow_tools=("save",), allow_skills=(), allow_capabilities=("saved-analysis",),
                   input_schema={"type": "object", "properties": {"entry": {"type": "string"}},
                                 "required": ["entry"]})
    return features


def _exit_before_parent_receipt(root_path: str) -> None:
    async def run() -> None:
        root = Path(root_path)
        async with (
            Persistence.open(_NAMESPACE, storage=PersistenceStorage.from_root(root / "runtime")) as state,
            Runtime.open(persistence=state, features=_features(root, crash=True, missing=False),
                         authorization=_HostAuthorization()) as runtime,
        ):
            await runtime.agents.get().create_session(_SESSION)
            turn = await _send(runtime)
            _append(root / "turn.log", turn.key.turn_id)
            await turn.wait_final(timeout_seconds=15)
        raise AssertionError("child result boundary not reached")

    asyncio.run(run())


def _exit_before_child_start(root_path: str) -> None:
    from unittest.mock import patch

    from linktools.ai.runtime._native_subagent import NativeSubagentAdmission

    async def exit_at_start(*_args, **_kwargs):
        os._exit(91)

    with patch.object(NativeSubagentAdmission, "commit_start", exit_at_start):
        _exit_before_parent_receipt(root_path)


async def _require_incomplete_checkpoint(state: Persistence, runtime: Runtime, key: SessionTurnKey, generation: int):
    with pytest.raises(AIError) as rejected:
        await runtime.sessions.recover_turn(_SESSION, key.turn_id, mode="resume", principal=runtime.default_principal)
    assert rejected.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert rejected.value.safe_details == {
        "recovery_stage": "tool_receipts", "reason": "delegate_parent_checkpoint_incomplete",
        "abandonable": True, "generation": generation,
    }
    row = await state.session_turns.get_turn(key)
    assert (row["state"], row["generation"]) == ("accepted", generation)
    return row


@pytest.mark.asyncio
async def test_reserved_child_remains_unstarted_after_parent_process_loss(tmp_path: Path) -> None:
    await _run_until_crash(_exit_before_child_start, str(tmp_path))
    [turn_id] = (tmp_path / "turn.log").read_text().splitlines()
    key = SessionTurnKey(_SESSION, turn_id)
    request_key = canonical_sha256({"kind": "subagent", "parent_execution_id": turn_id, "invocation_id": _DELEGATION})
    storage = PersistenceStorage.from_root(tmp_path / "runtime")
    features = _features(tmp_path, crash=False, missing=False)

    async with (
        Persistence.open(_NAMESPACE, storage=storage) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        tenant = runtime.tenant_id
        [reserved] = await state.execution.executions.list_children(turn_id, tenant_id=tenant)
        assert reserved.status is ExecutionStatus.PENDING_START and reserved.started_at is None
        original = await state.execution.idempotency.get("execution.subagent", request_key, tenant_id=tenant)
        assert original is not None and original.resource_id == reserved.execution_id
        assert original.status is IdempotencyStatus.RESERVED
        [operation] = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant)
        assert operation.tool_call_id == _DELEGATION and operation.result_payload is None
        assert operation.status is not ToolOperationStatus.COMPLETED
        await _expire(state.session_turns, key, generation=1)
        row = await _require_incomplete_checkpoint(state, runtime, key, 2)
        assert await state.execution.executions.list_children(turn_id, tenant_id=tenant) == (reserved,)
        assert await state.execution.idempotency.get("execution.subagent", request_key, tenant_id=tenant) == original
        assert await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant) == (operation,)

    async with (
        Persistence.open(_NAMESPACE, storage=storage) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        tenant = runtime.tenant_id
        assert (await _send(runtime)).key == key
        assert await state.session_turns.get_turn(key) == row
        await _require_incomplete_checkpoint(state, runtime, key, 3)
        assert await state.execution.executions.list_children(turn_id, tenant_id=tenant) == (reserved,)
        assert await state.execution.idempotency.get("execution.subagent", request_key, tenant_id=tenant) == original
        assert await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant) == (operation,)

    assert (tmp_path / "models.log").read_text().splitlines() == ["parent initial"]
    assert not (tmp_path / "effects.log").exists()
    assert not (tmp_path / "projections.log").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True], ids=["saved", "missing"])
async def test_terminal_child_projection_preserves_receipt_after_parent_process_loss(tmp_path: Path, missing: bool) -> None:
    await _run_until_crash(_exit_before_parent_receipt, str(tmp_path))
    [turn_id] = (tmp_path / "turn.log").read_text().splitlines()
    [child_id] = (tmp_path / "effects.log").read_text().splitlines()
    assert (tmp_path / "projections.log").read_text().splitlines() == [child_id]
    key = SessionTurnKey(_SESSION, turn_id)
    saved = tmp_path / f"{child_id}.txt"
    if missing:
        saved.unlink()

    storage = PersistenceStorage.from_root(tmp_path / "runtime")
    features = _features(tmp_path, crash=False, missing=missing)
    async with (
        Persistence.open(_NAMESPACE, storage=storage) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        principal, tenant = runtime.default_principal, runtime.tenant_id
        child_result = await runtime.executions.result(child_id, principal=principal)
        assert child_result.status is ExecutionStatus.SUCCEEDED
        assert child_result.output == {"text": "child output"}
        [original] = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant)
        assert original.tool_call_id == _DELEGATION and original.status is not ToolOperationStatus.COMPLETED
        await _expire(state.session_turns, key, generation=1)
        row = await _require_incomplete_checkpoint(state, runtime, key, 2)
        [settled] = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant)
        assert (settled.tool_operation_id, settled.execution_id, settled.agent_run_id, settled.tool_call_id,
                settled.tool_name, settled.binding_digest, settled.arguments_digest) == (
                    original.tool_operation_id, original.execution_id, original.agent_run_id, original.tool_call_id,
                    original.tool_name, original.binding_digest, original.arguments_digest,
                )
        assert settled.status is ToolOperationStatus.COMPLETED
        assert settled.result_payload is not None
        [receipt_message] = decode_model_messages(settled.result_payload.decode())
        [receipt] = receipt_message.parts
        assert isinstance(receipt, ToolReturnPart)
        assert receipt.tool_call_id == settled.tool_operation_id
        assert receipt.content["execution_id"] == child_id
        assert receipt.content["status"] == "SUCCEEDED"
        assert receipt.content["output"] == child_result.output
        assert receipt.content["data"] == (None if missing else {"analysis": _RESULT + "\n"})
        assert (await _send(runtime)).key == key
        assert await state.session_turns.get_turn(key) == row

    saved.unlink(missing_ok=True)
    async with (
        Persistence.open(_NAMESPACE, storage=storage) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        principal = runtime.default_principal
        assert (await _send(runtime)).key == key
        assert await state.session_turns.get_turn(key) == row
        assert await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=runtime.tenant_id) == (settled,)
        await _require_incomplete_checkpoint(state, runtime, key, 3)
        assert await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=runtime.tenant_id) == (settled,)
        assert await runtime.executions.result(child_id, principal=principal) == child_result

    assert (tmp_path / "effects.log").read_text().splitlines() == [child_id]
    assert (tmp_path / "projections.log").read_text().splitlines() == [child_id, child_id]
    assert (tmp_path / "models.log").read_text().splitlines() == ["parent initial", "child", "child"]
