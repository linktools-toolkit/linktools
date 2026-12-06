#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A reopened Web turn can first-start only its exact untouched child."""

import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from pydantic_ai.messages import BinaryContent, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart

from linktools.ai.capability import FileSystemCapability, SessionCapability, SubagentFailure, SubagentResult, SubagentResultDetails
from linktools.ai.core import JsonValue, ExecutionStatus, IdempotencyStatus, ToolOperationStatus, canonical_sha256
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model.messages import delegate_result_summary, tool_delivery_summary
from linktools.ai.observe import turn_diagnostics
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.turns import SessionTurnKey
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime._native_subagent import NativeSubagentAdmission
from linktools.ai.runtime._tool import RuntimeToolOperationBridge
from linktools.ai.workspace import ToolPermissionPolicy, Workspace, WorkspacePolicy

from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import _wait_for_committed
from .test_canonical_turn_subagents import _HEADERS, _SESSION, _HostAuthorization, _model


@pytest.mark.asyncio
@pytest.mark.parametrize(("outcome", "inherit"), (
    ("recovered", False), ("unknown-start-no-dispatch", False), ("unknown-settlement-no-handoff", False),
    ("reservation-missing", False), ("recovered", True), ("recovered-failure", False), ("recovered-failure", True), ("recovered-projector-error", False),
    ("recovered-structured-failure", False), ("recovered-partial", False), ("recovered-terminal-partial", False),
    ("recovered-failed-partial", False), ("recovered-failed-unconfirmed", False),
    ("recovered-failed-invalid-fields", False),
))
async def test_web_recovery_first_starts_only_the_original_reserved_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, outcome: str, inherit: bool,
) -> None:
    pytest.importorskip("starlette")
    from linktools.ai.web import create_app

    failed_partial = outcome == "recovered-failed-partial"
    failed_unconfirmed = outcome == "recovered-failed-unconfirmed"
    failed_invalid_fields = outcome == "recovered-failed-invalid-fields"
    projected_failure = failed_partial or failed_unconfirmed or failed_invalid_fields
    project_failure = projected_failure or outcome in {
        "recovered-failure", "recovered-projector-error", "recovered-structured-failure",
    }
    project_calls = []
    already_terminal = outcome == "recovered-terminal-partial"
    partial = outcome in {"recovered-partial", "recovered-terminal-partial"}
    projected_results: list[SubagentResult] = []

    async def project_success(result: SubagentResult) -> SubagentResultDetails:
        projected_results.append(result)
        assert result.output == {"text": "read the retained file"}
        return {"business_status": {"code": "research.pending_review", "reason": "One source was unavailable"},
                "delivery": {"requested": 2, "delivered": 1}}

    async def project_failed_child(failure: SubagentFailure) -> str | dict[str, JsonValue]:
        project_calls.append(failure)
        if outcome == "recovered-projector-error":
            raise RuntimeError("PRIVATE_PROJECTION_DETAILS")
        if projected_failure:
            assert failure.error_code == ErrorCode.TOOL_EXECUTION_FAILED.value
            if failed_invalid_fields:
                return {
                    "saved": [{"ref": "NOTE-example"}],
                    "delivery": {"requested": 2, "delivered": "1"},
                    "business_status": {"code": "invalid-not-namespaced", "reason": "not model safe"},
                    "delivery_status": "PARTIAL_SUCCESS", "error_code": "OVERRIDDEN",
                    "status": "SUCCEEDED", "execution_id": "not-the-child", "output": "not-terminal-output",
                }
            if failed_partial:
                return {
                    "saved": [{"ref": "NOTE-example"}],
                    "delivery": {"requested": 2, "delivered": 1, "internal": "not delivered"},
                    "business_status": {"code": "fixture.incomplete", "reason": "One item unavailable"},
                }
            return {"delivery_status": "PARTIAL_SUCCESS", "delivery": {"requested": 2, "delivered": 0}}
        if outcome == "recovered-structured-failure":
            return {"saved": [{"ref": "NOTE-example", "sections": [1, 2]}]}
        return "Synthetic committed item: NOTE-example"

    project = tmp_path / "project"
    project.mkdir()
    root_rule = project / "AGENTS.md"
    root_rule.write_text("PINNED-PARENT-RULE", encoding="utf-8")
    child_folder = project / "child"
    child_folder.mkdir()
    child_rule = child_folder / "AGENTS.md"
    child_rule.write_text("PINNED-CHILD-RULE", encoding="utf-8")
    attachment = child_folder / "fixture.txt"
    original_bytes = b"captured before interruption"
    attachment.write_bytes(original_bytes)
    workspace = Workspace.load(project, policy=WorkspacePolicy(tool_permissions=ToolPermissionPolicy(default="allow")))
    calls: list[str] = []
    returned_children: list[str] = []
    invocation = "original-delegate"

    async def parent(messages, info):
        results = [part for message in messages for part in message.parts
                   if isinstance(part, ToolReturnPart) and part.tool_call_id == invocation]
        if inherit and not results and not any(tool.name == "delegate_task" for tool in info.function_tools):
            return await child(messages, info)
        assert "PINNED-PARENT-RULE" in (info.instructions or "")
        assert "PINNED-CHILD-RULE" not in (info.instructions or "")
        if results:
            calls.append("parent continuation")
            [result] = results
            if project_failure:
                assert result.outcome == "failed"
                assert result.content["status"] == "FAILED"
                assert "output" not in result.content
                if projected_failure:
                    message = result.content["error"]
                    if failed_partial:
                        assert result.content["details"]["saved"] == [{"ref": "NOTE-example"}]
                        assert result.content["error_code"] == ErrorCode.TOOL_EXECUTION_FAILED.value
                        assert "stop_reason" not in result.content
                        assert "item_unavailable" in message
                        assert result.content["delivery_status"] == "PARTIAL_SUCCESS"
                        assert result.content["delivery"] == {"requested": 2, "delivered": 1}
                        assert result.content["business_status"] == {
                            "code": "fixture.incomplete", "reason": "One item unavailable",
                        }
                        assert delegate_result_summary(result) == {
                            "delivery_status": "PARTIAL_SUCCESS", "delivery": {"requested": 2, "delivered": 1},
                            "business_status": {"code": "fixture.incomplete"},
                        }
                    else:
                        assert "delivery_status" not in result.content
                        assert delegate_result_summary(result) is None
                        if failed_invalid_fields:
                            assert set(result.content) == {"error", "execution_id", "status", "error_code", "details"}
                            assert result.content["details"] == {
                                "saved": [{"ref": "NOTE-example"}], "status": "SUCCEEDED",
                                "execution_id": "not-the-child", "output": "not-terminal-output",
                            }
                    assert tool_delivery_summary(result) is None
                elif outcome == "recovered-structured-failure":
                    assert result.content["details"]["saved"] == [{"ref": "NOTE-example", "sections": [1, 2]}]
                    message = result.content["error"]
                else:
                    message = result.content["error"]
                    assert result.content.get("details") == (
                        {"note": "Synthetic committed item: NOTE-example"} if outcome != "recovered-projector-error" else None
                    )
                assert ("produced no result" in message) != failed_partial
                assert "PRIVATE_PROJECTION_DETAILS" not in message
                assert result.content["execution_id"] == project_calls[-1].child_execution_id
                returned_children.append(result.content["execution_id"])
            else:
                assert result.content["status"] == "SUCCEEDED"
                assert result.content["output"] == {"text": "read the retained file"}
                if partial:
                    assert result.content["business_status"] == {
                        "code": "research.pending_review", "reason": "One source was unavailable",
                    }
                    assert result.content["delivery"] == {"requested": 2, "delivered": 1}
                    assert tool_delivery_summary(result) == "1/2"
                    assert delegate_result_summary(result) == {
                        "business_status": {"code": "research.pending_review"},
                        "delivery": {"requested": 2, "delivered": 1},
                    }
                returned_children.append(result.content["execution_id"])
            return ModelResponse(parts=[TextPart("completed from retained delegation")])
        calls.append("parent dispatch")
        root_rule.write_text("CHANGED-PARENT-RULE", encoding="utf-8")
        args = {"task": "Read the retained file", "files": [attachment.relative_to(project).as_posix()]}
        if not inherit:
            args["id"] = "child"
        return ModelResponse(parts=[ToolCallPart("delegate_task", args, tool_call_id=invocation)])

    async def child(messages, info):
        calls.append("child dispatch")
        instructions = info.instructions or ""
        assert "PINNED-PARENT-RULE" in instructions and "PINNED-CHILD-RULE" in instructions
        assert "CHANGED-PARENT-RULE" not in instructions and "CHANGED-CHILD-RULE" not in instructions
        [prompt] = [part for message in messages for part in message.parts if isinstance(part, UserPromptPart)]
        assert [item.data for item in prompt.content if isinstance(item, BinaryContent)] == [original_bytes]
        if project_failure:
            raise AIError(
                ErrorCode.TOOL_EXECUTION_FAILED,
                safe_details={"reason": "item_unavailable"} if projected_failure else None,
            )
        return ModelResponse(parts=[TextPart("read the retained file")])

    async def stop_before_start(_proof, _commands, _claim):
        # Exact failure point: the original reservation and tool claim are
        # durable, but the native first-start CAS has not been attempted.
        raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)

    name = "web-recovered-reserved-child"
    features = RuntimeFeatures(name, defaults={
        "execution": {"retain_history": True},
        "session": {"phase_logging": True},
    })
    if project_failure:
        features.subagent_failure_projection = project_failed_child
    if partial:
        features.subagent_result_projection = project_success
    parent_model = _model("parent", parent)
    if inherit:
        parent_model.contract["input_mime_types"] = ["text/plain"]
    features.model("parent", parent_model)
    child_model = _model("child", child)
    child_model.contract["input_mime_types"] = ["text/plain"]
    features.model("child", child_model)
    configure_execution(features, retain_history=True)
    features.capability(SessionCapability(checkpoints=True))
    features.capability(FileSystemCapability(workspace))
    features.agent("default", model="parent", allow_subagents=("child",), allow_tools=(), allow_skills=())
    features.agent("child", model="child", allow_subagents=(), allow_tools=(), allow_skills=())
    storage = PersistenceStorage.from_root(tmp_path / "runtime")

    @asynccontextmanager
    async def open_host():
        async with (
            Persistence.open(name, storage=storage) as state,
            Runtime.open(persistence=state, features=features,
                         authorization=_HostAuthorization()) as runtime,
        ):
            app = create_app(runtime=runtime, local_workspace=True)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765") as http:
                yield state, runtime, http

    params = {"session_id": _SESSION}
    payload = {"prompt": "Delegate once", "request_id": "original-turn"}
    async def stop_before_reservation(_proof, _repository, _request, *, authority):
        raise AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)

    async def stop_before_receipt(bridge, decision, result):
        error = AIError(ErrorCode.STORAGE_RECOVERY_REQUIRED)
        await bridge.unknown(decision, error)
        raise error

    missing = outcome == "reservation-missing"
    with monkeypatch.context() as fault:
        if missing:
            fault.setattr(NativeSubagentAdmission, "reserve", stop_before_reservation)
        elif already_terminal:
            fault.setattr(RuntimeToolOperationBridge, "complete", stop_before_receipt)
        else:
            fault.setattr(NativeSubagentAdmission, "commit_start", stop_before_start)
        async with open_host() as (state, runtime, http):
            create = await http.post("/api/sessions", headers=_HEADERS,
                                     json={"session_id": _SESSION, "request_id": "create"})
            assert create.status_code == 201, create.text
            posted = await http.post("/api/session/messages", params=params, headers=_HEADERS, json=payload)
            assert posted.status_code == 202, posted.text
            turn_id = posted.json()["turn_id"]
            key = SessionTurnKey(_SESSION, turn_id)

            async def original_tool():
                values = await state.checkpoint.tools.list_by_execution(turn_id, tenant_id=runtime.tenant_id)
                return next((value for value in values if value.tool_call_id == invocation), None)

            original = await _wait_for_committed(
                original_tool, lambda value: value is not None and value.status is ToolOperationStatus.EFFECT_UNKNOWN,
            )
            children = await state.execution.executions.list_children(turn_id, tenant_id=runtime.tenant_id)
            if missing:
                assert not children
                reserved = None
            else:
                [reserved] = children
                if already_terminal:
                    assert reserved.status is ExecutionStatus.SUCCEEDED
                else:
                    assert reserved.status is ExecutionStatus.PENDING_START and reserved.started_at is None
            assert calls == (["parent dispatch", "child dispatch"] if already_terminal else ["parent dispatch"])
            await runtime.handoff()

    attachment.unlink()
    child_rule.write_text("CHANGED-CHILD-RULE", encoding="utf-8")
    request_key = canonical_sha256({"kind": "subagent", "parent_execution_id": turn_id, "invocation_id": invocation})
    async with open_host() as (state, runtime, http):
        turns = state.session_turns
        tenant_id = runtime.tenant_id
        initial = await state.execution.idempotency.get("execution.subagent", request_key, tenant_id=tenant_id)
        if missing:
            assert initial is None
        else:
            assert (initial.resource_id, initial.status) == (
                reserved.execution_id, IdempotencyStatus.COMPLETED if already_terminal else IdempotencyStatus.RESERVED,
            )
        async with turns._context.engine.begin() as connection:
            changed = await connection.execute(
                turns._turns.update().filter_by(**turns._turn_values(key), generation=1, state="accepted")
                .values(lease_until=0),
            )
            assert changed.rowcount == 1

        def no_new_reservation(*_args, **_kwargs):
            pytest.fail("recovery must not reserve another child")

        monkeypatch.setattr(state.execution.executions, "reserve_native_subagent", no_new_reservation)
        unknown_start = outcome == "unknown-start-no-dispatch"
        unknown_settlement = outcome == "unknown-settlement-no-handoff"
        commands = runtime._execution_service.runtime_backend()._runtime_commands
        if unknown_start:
            commit = commands.commit_recovered_native_subagent_start

            async def lose_start_ack(*args, **kwargs):
                started = await commit(*args, **kwargs)
                assert started.execution_id == reserved.execution_id
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})

            monkeypatch.setattr(commands, "commit_recovered_native_subagent_start", lose_start_ack)
        if unknown_settlement:
            settle = commands.settle_native_subagent_result

            async def lose_settlement_ack(*args, **kwargs):
                completed = await settle(*args, **kwargs)
                assert completed.status is ToolOperationStatus.COMPLETED
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})

            monkeypatch.setattr(commands, "settle_native_subagent_result", lose_settlement_ack)

        with caplog.at_level(logging.INFO, logger=turn_diagnostics._logger.name):
            recovered = await http.post(
                "/api/session/recover", params=params, headers=_HEADERS,
                json={"turn_id": turn_id, "request_id": "recover"},
            )
        if unknown_start or unknown_settlement:
            logs = [record.getMessage() for record in caplog.records]
            [phase] = [line for line in logs if "phase=recover status=failed" in line]
            assert "turn_id=None" in phase and "error_code=STORAGE_RECOVERY_REQUIRED" in phase
            correlation = re.search(r"correlation_id=([0-9a-f]{32})", phase)
            assert correlation
            assert any("phase=recover_history " in line and f"turn_id={turn_id!r}" in line
                       and f"correlation_id={correlation[1]}" in line for line in logs)
            operation_id = recovered.json()["operation_id"]
            [warning] = [line for line in logs if "Session recover blocked:" in line]
            assert f"operation_id={operation_id!r}" in warning and f"correlation_id={correlation[1]}" in warning
            assert all(value not in line for line in (phase, warning) for value in (
                payload["prompt"], "Read the retained file", original_bytes.decode(), attachment.name,
            ))
        children = await state.execution.executions.list_children(turn_id, tenant_id=tenant_id)
        receipt = await state.execution.idempotency.get("execution.subagent", request_key, tenant_id=tenant_id)
        row = await turns.get_turn(key)
        settled = await state.checkpoint.tools.get_operation(original.tool_operation_id, tenant_id=tenant_id)
        if missing:
            assert recovered.status_code == 200 and recovered.json() == {"accepted": True}, recovered.text
            assert row["state"] == "failed" and row["generation"] == 2
            assert settled == original
            assert not children and receipt is None
            assert (await turns.get_session(key.session_id))["active_turn_id"] is None
            assert calls == ["parent dispatch"] and returned_children == []
            return
        [same_child] = children
        assert receipt.resource_id == same_child.execution_id == reserved.execution_id
        assert receipt.request_digest == initial.request_digest
        assert row["generation"] == 2
        assert await state.execution.executions.get(turn_id, tenant_id=tenant_id) is None

        if unknown_start:
            assert recovered.status_code == 503 and recovered.json()["code"] == "STORAGE_RECOVERY_REQUIRED", recovered.text
            assert recovered.json()["safe_details"] == {
                "recovery_stage": "subagent", "reason": "native_child_recovery_unconfirmed",
            }
            assert row["state"] == "accepted" and settled == original
            assert same_child.status is ExecutionStatus.STARTED and same_child.agent_run_seq == 0
            assert receipt.status is IdempotencyStatus.STARTED
            assert calls == ["parent dispatch"] and returned_children == []
        elif unknown_settlement:
            assert recovered.status_code == 503 and recovered.json()["code"] == "STORAGE_RECOVERY_REQUIRED", recovered.text
            assert recovered.json()["safe_details"] == {
                "recovery_stage": "subagent", "reason": "native_child_result_commit_unconfirmed",
            }
            assert row["state"] == "accepted" and settled.status is ToolOperationStatus.COMPLETED
            assert same_child.status is ExecutionStatus.SUCCEEDED and not same_child.retention_closed
            assert calls == ["parent dispatch", "child dispatch"] and returned_children == []
        else:
            assert recovered.status_code == 200 and recovered.json()["accepted"], recovered.text
            assert row["state"] == "succeeded"
            if project_failure:
                assert settled.status is ToolOperationStatus.FAILED
                assert same_child.status is ExecutionStatus.FAILED
                assert [(value.parent_execution_id, value.invocation_id, value.child_execution_id)
                        for value in project_calls] == [(turn_id, invocation, reserved.execution_id)]
            else:
                assert settled.status is ToolOperationStatus.COMPLETED
                assert same_child.status is ExecutionStatus.SUCCEEDED
                assert receipt.status is IdempotencyStatus.COMPLETED
            assert same_child.retention_closed
            assert calls == ["parent dispatch", "child dispatch", "parent continuation"]
            assert returned_children == [reserved.execution_id]
            replay = await http.post("/api/session/messages", params=params, headers=_HEADERS, json=payload)
            assert replay.json()["turn_id"] == turn_id
            result = await runtime.history.turn_result(_SESSION, turn_id, principal=runtime.default_principal)
            assert result["output"] == {"text": "completed from retained delegation"}
            if projected_failure:
                stored = await http.get("/api/session", params={**params, "turn_id": turn_id})
                assert stored.status_code == 200, stored.text
                [tool] = [item for item in stored.json()["process"] if item["key"] == f"tool:{invocation}"]
                assert tool["status"] == "FAILED"
                if failed_partial:
                    assert tool["delegate_result"] == {
                        "delivery_status": "PARTIAL_SUCCESS", "delivery": {"requested": 2, "delivered": 1},
                        "business_status": {"code": "fixture.incomplete"},
                    }
                else:
                    assert tool.get("delegate_result") is None
            if partial:
                stored = await http.get("/api/session", params={**params, "turn_id": turn_id})
                assert stored.status_code == 200, stored.text
                [tool] = [item for item in stored.json()["process"] if item["key"] == f"tool:{invocation}"]
                assert tool["delegate_result"] == {
                    "business_status": {"code": "research.pending_review"},
                    "delivery": {"requested": 2, "delivered": 1},
                }
            assert calls == ["parent dispatch", "child dispatch", "parent continuation"]
            assert [(value.parent_execution_id, value.invocation_id, value.child_execution_id, value.subagent_id)
                    for value in projected_results] == (
                        [(turn_id, invocation, reserved.execution_id, "child")] * (2 if already_terminal else 1)
                        if partial else []
                    )
