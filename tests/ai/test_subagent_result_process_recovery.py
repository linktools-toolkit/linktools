#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recover a delegated result when the producing process dies before its parent receipt."""

import asyncio
import os
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.capability import AgentContext, AgentResultCapability, AgentResultContext, SessionCapability
from linktools.ai.core import ExecutionStatus, ToolOperationStatus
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


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [False, True], ids=["saved", "missing"])
async def test_terminal_child_projection_recovers_after_parent_process_loss(tmp_path: Path, missing: bool) -> None:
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
        assert (await runtime.executions.result(child_id, principal=principal)).status is ExecutionStatus.SUCCEEDED
        [original] = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant)
        assert original.tool_call_id == _DELEGATION and original.status is not ToolOperationStatus.COMPLETED
        await _expire(state.session_turns, key, generation=1)
        assert await runtime.sessions.recover_turn(_SESSION, turn_id, mode="resume", principal=principal)
        replay = await _send(runtime)
        assert replay.key == key and (await replay.wait_final(timeout_seconds=15)).status is ExecutionStatus.SUCCEEDED
        [settled] = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant)
        assert settled.tool_operation_id == original.tool_operation_id and settled.status is ToolOperationStatus.COMPLETED

    saved.unlink(missing_ok=True)
    async with (
        Persistence.open(_NAMESPACE, storage=storage) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        replay = await _send(runtime)
        assert replay.key == key and (await replay.wait_final(timeout_seconds=15)).status is ExecutionStatus.SUCCEEDED
        assert await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=runtime.tenant_id) == (settled,)

    assert (tmp_path / "effects.log").read_text().splitlines() == [child_id]
    assert (tmp_path / "projections.log").read_text().splitlines() == [child_id, child_id]
    assert (tmp_path / "models.log").read_text().splitlines() == [
        "parent initial", "child", "child", "parent continued",
    ]
