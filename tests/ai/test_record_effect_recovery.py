#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recorded data follows the same committed outcome as its tool receipt."""

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness.step_persistence import StepPersistence
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.agent import AgentRecordRule
from linktools.ai.capability import AgentContext, ToolResultsCapability
from linktools.ai.core import ExecutionStatus, JsonValue, ToolOperationStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ToolEffectApplied
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.persistence.commands import ToolStateCommands
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.spec import AgentRecordRef

from ._runtime_test_helpers import _Models, _UsageFunctionModel


@pytest.mark.asyncio
@pytest.mark.parametrize("disruption", ("lost_ack", "unknown_effect", "operator_applied"))
async def test_recording_recovery_does_not_repeat_or_infer_tool_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disruption: str,
) -> None:
    namespace = "record-effect-recovery"
    calls: list[str] = []
    rule_updates: list[str] = []
    guarded: list[str] = []

    class ObserveCall(ToolResultsCapability):
        async def tool_call(self, context, tool, arguments):
            assert tool.name == "save"
            guarded.append(arguments["name"])
    lost_acknowledgements = 0

    async def save(ctx: AgentContext[None], name: str) -> dict[str, str]:
        calls.append(name)
        if name == "uncertain":
            raise TimeoutError("external result unavailable")
        return {"ref": name}

    def record_refs(previous: JsonValue, result: JsonValue) -> JsonValue:
        assert isinstance(previous, list) and isinstance(result, dict) and isinstance(result["ref"], str)
        rule_updates.append(result["ref"])
        return [*previous, result["ref"]]

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("save", {"name": "confirmed"}, tool_call_id="save-confirmed")])
        if disruption != "lost_ack" and len(returns) == 1:
            return ModelResponse(parts=[ToolCallPart("save", {"name": "uncertain"}, tool_call_id="save-uncertain")])
        return ModelResponse(parts=[TextPart("done")])

    original = ToolStateCommands.commit_tool_terminal_boundary

    async def lose_ack(commands: ToolStateCommands, *args, **kwargs):
        nonlocal lost_acknowledgements
        committed = await original(commands, *args, **kwargs)
        if kwargs.get("record_update") is not None and not lost_acknowledgements:
            lost_acknowledgements += 1
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "test_lost_tool_ack"})
        return committed

    if disruption == "lost_ack":
        monkeypatch.setattr(ToolStateCommands, "commit_tool_terminal_boundary", lose_ack)

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'recovery.db'}")
    try:
        await provision_database(engine)

        def features() -> RuntimeFeatures:
            native = SqlStepStore(engine, namespace=namespace, tenant_id="default")
            product = RuntimeFeatures(namespace)
            product.capability(StepPersistence(store=native, capture_frontier=True), scope="runtime")
            product.model("default", _Models(_UsageFunctionModel(respond)))
            product.tool(save, effect_policy="non_replay_safe")
            product.capability(ObserveCall(), id="observe-call", scope="agent")
            product.record(AgentRecordRule(
                id="saved-refs", schema={"type": "array", "items": {"type": "string"}},
                initial=[], on_committed={"save": record_refs},
            ))
            product.agent("default", allow_tools=("save",), allow_skills=(), allow_subagents=(),
                          record={"refs": AgentRecordRef("saved-refs")})
            return product

        async with Persistence.open(namespace, storage=PersistenceStorage.sql(engine)) as state, Runtime.open(
            persistence=state, features=features(),
        ) as runtime:
            execution = await runtime.agents.get().start("Save artifacts.")
            if disruption != "lost_ack":
                with pytest.raises(AIError) as interrupted:
                    await execution.wait(timeout_seconds=10)
                assert interrupted.value.code is ErrorCode.TOOL_EFFECT_UNKNOWN
            else:
                assert (await execution.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
            execution_id = execution.execution_id
            row = await state.execution.executions.get(execution_id, tenant_id="default")
            assert row is not None and row.recorded_data == {"refs": ["confirmed"]}
            assert rule_updates == ["confirmed"]

        async with Persistence.open(namespace, storage=PersistenceStorage.sql(engine)) as reopened, Runtime.open(
            persistence=reopened, features=features(),
        ) as remote:
            row = await reopened.execution.executions.get(execution_id, tenant_id="default")
            assert row is not None and row.recorded_data == {"refs": ["confirmed"]}
            operations = await reopened.checkpoint.tools.list_by_execution(execution_id, tenant_id="default")
            operation_statuses = {operation.tool_call_id: operation.status for operation in operations}
            assert operation_statuses["save-confirmed"] is ToolOperationStatus.COMPLETED
            assert rule_updates == ["confirmed"]
            if disruption != "lost_ack":
                assert row.status is ExecutionStatus.RECOVERY_REQUIRED
                assert operation_statuses["save-uncertain"] is ToolOperationStatus.EFFECT_UNKNOWN
                handle = await remote.executions.get(execution_id)
                effect, = await handle.recovery_effects()
                assert effect.tool_call_id == "save-uncertain"
                with pytest.raises(AIError) as unresolved:
                    await handle.recover()
                assert unresolved.value.code is ErrorCode.TOOL_EFFECT_UNKNOWN
                assert calls == ["confirmed", "uncertain"]
                if disruption == "operator_applied":
                    first = await handle.resolve_tool_effect(
                        effect.operation_id, expected_fence=effect.fence,
                        resolution=ToolEffectApplied({"ref": "manual-confirmed"}),
                        idempotency_key="confirm-external-save",
                    )
                    assert first.status is ToolOperationStatus.COMPLETED
                    replay = await handle.resolve_tool_effect(
                        effect.operation_id, expected_fence=effect.fence,
                        resolution=ToolEffectApplied({"ref": "manual-confirmed"}),
                        idempotency_key="confirm-external-save",
                    )
                    assert replay == first
                    with pytest.raises(AIError) as different:
                        await handle.resolve_tool_effect(
                            effect.operation_id, expected_fence=effect.fence,
                            resolution=ToolEffectApplied({"ref": "different"}),
                            idempotency_key="confirm-external-save",
                        )
                    assert different.value.code is ErrorCode.IDEMPOTENCY_CONFLICT
                    updated = await reopened.execution.executions.get(execution_id, tenant_id="default")
                    assert updated is not None and updated.recorded_data == {"refs": ["confirmed", "manual-confirmed"]}
                    assert rule_updates == ["confirmed", "manual-confirmed"]
                    await handle.recover()
                    assert (await handle.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
                    assert calls == ["confirmed", "uncertain"]
            else:
                assert row.status is ExecutionStatus.SUCCEEDED
                assert calls == ["confirmed"] and lost_acknowledgements == 1
        assert guarded == calls
    finally:
        await engine.dispose()
