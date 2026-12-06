#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A delegating parent sees the confirmed result of a one-request child."""

from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.capability import SessionCapability, SubagentFailure, SubagentResult, SubagentResultDetails
from linktools.ai.core import ExecutionStatus, JsonValue, ToolOperationStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model.messages import tool_delivery_summary
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.turns import SessionTurnKey
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime._tool import RuntimeToolOperationBridge
from linktools.ai.spec import AgentUsageLimits
from linktools.ai.web import create_app

from ._runtime_test_helpers import _wait_for_committed, configure_execution
from .test_canonical_turn_subagents import _HEADERS, _SESSION, _HostAuthorization, _model


@pytest.mark.asyncio
@pytest.mark.parametrize(("submit_output", "lost_failure_receipt"), [
    (True, False), (False, False), (False, True),
], ids=["confirmed-output", "no-opt-in", "recover-failed-partial"])
async def test_native_child_can_submit_confirmed_output_before_request_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, submit_output: bool, lost_failure_receipt: bool,
) -> None:
    saved = tmp_path / "confirmed.txt"
    invocation = "original-delegate"
    output = {"confirmed": "NOTE-example"}
    calls = []
    returns = []

    async def save_note(_ctx) -> str:
        with saved.open("x") as file:
            file.write(output["confirmed"])
        return output["confirmed"]

    class FinishConfirmedNote(AbstractCapability):
        async def after_tool_execute(self, ctx: RunContext, *, call, tool_def, args, result):
            if tool_def.name == "save_note":
                [tool] = ctx.output_tools
                await ctx.submit_output(tool, {"confirmed": result})
            return result

    async def project(result: SubagentResult) -> SubagentResultDetails:
        assert result.output == output
        return {"business_status": {"code": "notes.pending_review"},
                "delivery": {"requested": 2, "delivered": 1}}

    async def project_failure(failure: SubagentFailure) -> dict[str, JsonValue]:
        assert failure.error_code == ErrorCode.EXECUTION_USAGE_LIMIT_EXCEEDED.value
        return {"saved": [saved.read_text()], "delivery": {"requested": 2, "delivered": 1}}

    async def parent(messages, _info):
        results = [part for message in messages for part in message.parts
                   if isinstance(part, ToolReturnPart) and part.tool_call_id == invocation]
        if results:
            calls.append("parent continuation")
            [part] = results
            returns.append(part)
            if submit_output:
                assert part.content["output"] == output
                assert part.content["status"] == "SUCCEEDED"
                assert tool_delivery_summary(part) == "1/2"
            else:
                assert part.outcome == "failed"
                assert part.content["status"] == "FAILED"
                assert "output" not in part.content
                if lost_failure_receipt:
                    assert part.content["delivery_status"] == "PARTIAL_SUCCESS"
                    assert part.content["details"]["saved"] == [output["confirmed"]]
                    assert part.content["error_code"] == ErrorCode.EXECUTION_USAGE_LIMIT_EXCEEDED.value
            return ModelResponse(parts=[TextPart("done")])
        calls.append("parent dispatch")
        return ModelResponse(parts=[ToolCallPart("delegate_task", {"id": "child", "task": "Save two notes"},
                                                tool_call_id=invocation)])

    async def child(_messages, _info):
        calls.append("child dispatch")
        return ModelResponse(parts=[ToolCallPart("save_note", {}, tool_call_id="save-confirmed")])

    name = "native-graceful-output"
    features = RuntimeFeatures(name)
    configure_execution(features, retain_history=True)
    features.capability(SessionCapability(checkpoints=True))
    features.model("parent", _model("parent", parent))
    features.model("child", _model("child", child))
    features.tool(save_note, effect_policy="non_replay_safe")
    if submit_output:
        features.capability(FinishConfirmedNote(), id="finish_confirmed_note")
    features.subagent_result_projection = project
    if lost_failure_receipt:
        features.subagent_failure_projection = project_failure
    features.agent("default", model="parent", allow_subagents=("child",), allow_tools=(), allow_skills=())
    features.agent(
        "child", model="child", allow_subagents=(), allow_tools=("save_note",), allow_skills=(),
        usage_limits=AgentUsageLimits(model_requests=1),
        output_schema={"type": "object", "required": ["confirmed"], "additionalProperties": False,
                       "properties": {"confirmed": {"type": "string"}}},
    )
    storage = PersistenceStorage.from_root(tmp_path / "runtime")

    @asynccontextmanager
    async def open_host():

        async with (
            Persistence.open(name, storage=storage) as state,
            Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
        ):
            app = create_app(runtime=runtime, local_workspace=True)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765") as http:
                yield state, runtime, http

    params = {"session_id": _SESSION}
    payload = {"prompt": "Delegate once", "request_id": "original-turn"}
    receipt_method = "fail" if lost_failure_receipt else "complete"
    persist_receipt = getattr(RuntimeToolOperationBridge, receipt_method)
    interrupt_receipt = submit_output or lost_failure_receipt

    async def stop_before_parent_receipt(bridge, decision, result):
        if bridge._execution_id != turn_id:
            return await persist_receipt(bridge, decision, result)
        error = AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)
        await bridge.unknown(decision, error)
        raise error

    async with open_host() as (state, runtime, http):
        created = await http.post("/api/sessions", headers=_HEADERS, json={"session_id": _SESSION, "request_id": "create"})
        assert created.status_code == 201, created.text
        with monkeypatch.context() as fault:
            if interrupt_receipt:
                fault.setattr(RuntimeToolOperationBridge, receipt_method, stop_before_parent_receipt)
            posted = await http.post("/api/session/messages", params=params, headers=_HEADERS, json=payload)
            assert posted.status_code == 202, posted.text
            turn_id = posted.json()["turn_id"]
            key = SessionTurnKey(_SESSION, turn_id)
            tenant_id = runtime.tenant_id

            async def original_tool():
                values = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=tenant_id)
                return next((value for value in values if value.tool_call_id == invocation), None)

            expected = ToolOperationStatus.EFFECT_UNKNOWN if interrupt_receipt else ToolOperationStatus.FAILED
            original = await _wait_for_committed(
                original_tool, lambda value: value is not None and value.status is expected,
            )
            [child_record] = await state.execution.executions.list_children(turn_id, tenant_id=tenant_id)
            assert child_record.status is (ExecutionStatus.SUCCEEDED if submit_output else ExecutionStatus.FAILED)
            assert saved.read_text() == output["confirmed"]
            if not interrupt_receipt:
                await _wait_for_committed(lambda: state.session_turns.get_turn(key),
                                          lambda row: row is not None and row["state"] == "succeeded")
                assert calls == ["parent dispatch", "child dispatch", "parent continuation"]
                return
            assert calls == ["parent dispatch", "child dispatch"]
            await runtime.handoff()

    async with open_host() as (state, runtime, http):
        turns = state.session_turns
        async with turns._context.engine.begin() as connection:
            changed = await connection.execute(
                turns._turns.update().filter_by(**turns._turn_values(key), generation=1, state="accepted")
                .values(lease_until=0),
            )
            assert changed.rowcount == 1
        recovered = await http.post("/api/session/recover", params=params, headers=_HEADERS,
                                    json={"turn_id": turn_id, "request_id": "recover"})
        assert recovered.status_code == 200 and recovered.json()["accepted"], recovered.text
        [same_child] = await state.execution.executions.list_children(turn_id, tenant_id=runtime.tenant_id)
        assert same_child.execution_id == child_record.execution_id
        settled = await state.checkpoint.tools.get_operation(original.tool_operation_id, tenant_id=runtime.tenant_id)
        assert settled.status is (ToolOperationStatus.FAILED if lost_failure_receipt else ToolOperationStatus.COMPLETED)
        assert same_child.status is child_record.status
        [returned] = returns
        assert returned.content["execution_id"] == child_record.execution_id
        replay = await http.post("/api/session/messages", params=params, headers=_HEADERS, json=payload)
        assert replay.json()["turn_id"] == turn_id
        assert saved.read_text() == output["confirmed"]
        assert calls == ["parent dispatch", "child dispatch", "parent continuation"]
