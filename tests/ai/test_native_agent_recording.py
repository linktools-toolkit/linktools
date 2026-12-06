#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native Agent recording reaches the parent model through a real delegation."""

from collections import Counter
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness.step_persistence import StepPersistence
from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.agent import AgentRecordRule
from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus, JsonValue
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.spec import AgentRecordRef

from ._runtime_test_helpers import _Models, _UsageFunctionModel


async def _run_recording(tmp_path: Path, scenario: str) -> dict[str, Counter[str]]:
    namespace = "native-agent-recording"
    saved: list[str] = []
    save_execution_ids: set[str] = set()
    values_seen_before_terminal: list[JsonValue] = []
    feedback: list[tuple[str, JsonValue]] = []
    phase: str | None = None
    sql: dict[str, Counter[str]] = {"tools": Counter(), "handoff": Counter()}

    def executed(_connection, _cursor, statement, _parameters, _context, _many):
        if phase is not None:
            verb = statement.split(maxsplit=1)[0].upper()
            if verb in {"SELECT", "INSERT", "UPDATE", "DELETE"}:
                sql[phase][verb] += 1

    async def save(ctx: AgentContext[None], name: str) -> dict[str, str]:
        save_execution_ids.add(ctx.execution_id)
        saved.append(name)
        return {"ref": name}

    def record_refs(current: JsonValue, result: JsonValue) -> JsonValue:
        assert isinstance(current, list) and isinstance(result, dict)
        return [*current, result["ref"]]

    def record_count(current: JsonValue, result: JsonValue) -> JsonValue:
        assert isinstance(current, int) and isinstance(result, dict)
        return current + 1

    async def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal phase
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            assert {tool.name for tool in info.function_tools} == {"save"}
            phase = "tools"
            return ModelResponse(parts=[
                ToolCallPart("save", {"name": "foo"}, tool_call_id="save-foo"),
                ToolCallPart("save", {"name": "bar"}, tool_call_id="save-bar"),
            ])
        phase = None  # Do not count the test's own durable inspection.
        assert sorted(part.content["ref"] for part in returns) == ["bar", "foo"]
        child_id, = save_execution_ids
        running = await persistence.execution.executions.get(child_id, tenant_id="default")
        assert running is not None and running.status is ExecutionStatus.STARTED
        values_seen_before_terminal.append(None if running.recorded_data is None else dict(running.recorded_data))
        phase = "handoff"
        if scenario == "failure":
            raise AIError(ErrorCode.MODEL_UNAVAILABLE, retryable=False)
        return ModelResponse(parts=[TextPart("Artifacts saved.")])

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal phase
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            phase = None
            receipt, = returns
            feedback.append((receipt.outcome, receipt.content))
            return ModelResponse(parts=[TextPart("Finished delegation.")])
        assert "delegate_task" in {tool.name for tool in info.function_tools}
        return ModelResponse(parts=[ToolCallPart(
            "delegate_task", {"id": "child", "task": "save two artifacts"}, tool_call_id="delegate-child",
        )])

    tmp_path.mkdir(exist_ok=True)
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'recording.db'}")
    try:
        await provision_database(engine)
        event.listen(engine.sync_engine, "after_cursor_execute", executed)
        native = SqlStepStore(engine, namespace=namespace, tenant_id="default")
        features = RuntimeFeatures(namespace)
        features.capability(StepPersistence(store=native, capture_frontier=True), scope="runtime")
        features.model("parent", _Models(_UsageFunctionModel(parent)))
        features.model("child", _Models(_UsageFunctionModel(child)))
        features.tool(save, effect_policy="none")
        features.record(AgentRecordRule(
            id="saved-refs",
            schema={"type": "array", "items": {"type": "string"}},
            initial=[],
            on_committed={"save": record_refs},
        ))
        features.record(AgentRecordRule(
            id="saved-count", schema={"type": "integer"}, initial=0, on_committed={"save": record_count},
        ))
        features.record(AgentRecordRule(
            id="unused-rule", schema={"type": "integer"}, initial=0, on_committed={},
        ))
        configured = {
            "unconfigured": {},
            "unmatched": {"unused": AgentRecordRef("unused-rule")},
            "single": {"refs": AgentRecordRef("saved-refs")},
        }.get(scenario, {
            "refs": AgentRecordRef("saved-refs"),
            "failure_count": AgentRecordRef("saved-count", return_on=("failed",)),
        })
        features.agent("default", model="parent", allow_tools=(), allow_skills=(), allow_subagents=("child",))
        features.agent(
            "child", model="child", allow_tools=("save",), allow_skills=(), allow_subagents=(),
            record=configured,
        )
        async with Persistence.open(namespace, storage=PersistenceStorage.sql(engine)) as persistence, Runtime.open(
            persistence=persistence, features=features,
        ) as runtime:
            execution = await runtime.agents.get().start("Delegate once.")
            assert (await execution.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
            child_view, = await runtime.executions.list_children(
                execution.execution_id, principal=runtime.default_principal,
            )
            assert sorted(saved) == ["bar", "foo"]
            (outcome, receipt), = feedback
            assert isinstance(receipt, dict) and receipt["execution_id"] == child_view.execution_id
            if scenario == "failure":
                assert outcome == "failed"
                assert receipt["status"] == "FAILED" and "output" not in receipt
                assert receipt["error_code"] == "MODEL_UNAVAILABLE"
            else:
                assert outcome == "success"
                assert receipt["status"] == "SUCCEEDED" and receipt["output"] == {"text": "Artifacts saved."}
            (recorded_while_running,) = values_seen_before_terminal
            if scenario in {"unconfigured", "unmatched"}:
                assert recorded_while_running is None
                if scenario == "unconfigured":
                    assert "data" not in receipt
                else:
                    assert receipt["data"] == {"unused": 0}
                assert not await persistence.checkpoint.tools.list_by_execution(
                    child_view.execution_id, tenant_id="default",
                )
            else:
                assert isinstance(recorded_while_running, dict)
                assert sorted(recorded_while_running["refs"]) == ["bar", "foo"]
                if scenario != "single":
                    assert recorded_while_running["failure_count"] == 2
                data = receipt["data"]
                assert isinstance(data, dict)
                assert sorted(data["refs"]) == ["bar", "foo"]
                if scenario == "failure":
                    assert data["failure_count"] == 2
                else:
                    assert "failure_count" not in data
        return sql
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_failed_delegation_reports_data_durably_captured_before_termination(tmp_path: Path) -> None:
    await _run_recording(tmp_path, "failure")


@pytest.mark.asyncio
async def test_recording_sql_does_not_scale_with_slot_count(tmp_path: Path, record_property) -> None:
    results = {
        name: await _run_recording(tmp_path / name, name)
        for name in ("unconfigured", "unmatched", "single", "success")
    }
    record_property("recording_sql_statements", repr(results))
    assert all(counts for run in results.values() for counts in run.values())
    assert results["unconfigured"]["tools"] == results["unmatched"]["tools"]
    assert results["single"] == results["success"]
