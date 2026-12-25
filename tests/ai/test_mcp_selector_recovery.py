#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MCP display identity is retained across native tool-call recovery."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.capability import TOOL_MCP_SELECTOR_METADATA_KEY, TraceCapability
from linktools.ai.core import ExecutionStatus, Principal
from linktools.ai.history._step_event_projection import project_trace_payload
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.runs import StepEvent
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime._agent_run_recorder import AgentRunRecorder
from linktools.ai.spec import mcp_tool_selector
from linktools.ai.runtime._mcp import _model_tool_name
from tests.ai._runtime_test_helpers import _Models, _UsageFunctionModel, model_features, native_checkpoint
from tests.ai.test_tool_result_processing import _server


async def _run(root: Path, *, recover: bool) -> None:
    principal = Principal("test", "tenant", "service")
    call_id = "mcp-call"
    if not recover:
        async def exit_before_tool_start(*args: object, **kwargs: object) -> None:
            # The model response is committed, but the tool has not been dispatched.
            os._exit(73)

        AgentRunRecorder.record_tool_start = exit_before_tool_start

    async def model(messages, info) -> ModelResponse:
        if recover:
            assert any(
                isinstance(part, ToolReturnPart) and part.tool_call_id == call_id
                for message in messages for part in message.parts
            ), "Recovery must not ask the model for the same tool call again"
            return ModelResponse([TextPart("complete")])

        (tool,) = info.function_tools
        (root / "model-tool").write_text(tool.name, encoding="utf-8")
        return ModelResponse(
            [ToolCallPart(tool.name, {"page": 1}, call_id)],
            metadata={"linktools.ai.mcp_call_selectors": {call_id: "mcp:spoof:spoof"}},
        )

    features = RuntimeFeatures("mcp-selector-recovery", defaults={"execution": {"retain_history": True}})
    features.capability(TraceCapability())
    features.capability(native_checkpoint(database=root / "step.sqlite"))
    features.mcp(_server(root, text=True))
    features.agent("default", model="default", allow_tools=(mcp_tool_selector("renderer", "render"),))
    model_features(_Models(_UsageFunctionModel(model)), features)
    async with (
        Persistence.open(
            "mcp-selector-recovery", storage=PersistenceStorage.sqlite(root / "state.sqlite"), tenant_id="tenant",
        ) as state,
        Runtime.open(persistence=state, features=features, metrics=None) as runtime,
    ):
        if not recover:
            execution = await runtime.agents.get("default").start("read", principal=principal, idempotency_key="start")
            (root / "execution").write_text(execution.execution_id, encoding="utf-8")
            await execution.wait(timeout_seconds=15)
            raise AssertionError("Did not reach the pre-dispatch exit")

        execution_id = (root / "execution").read_text(encoding="utf-8")
        await runtime.executions.recover(execution_id, principal=principal, idempotency_key="recover")
        execution = await runtime.executions.get(execution_id, principal=principal)
        observed = []

        async def capture(event) -> None:
            payload = event.event.payload
            if isinstance(payload, dict) and payload.get("call_id") == call_id:
                observed.append((event.event.event_type, payload.get("mcp_selector")))

        result = (await execution.wait(timeout_seconds=15, on_event=capture)).result
        assert result is not None and result.status is ExecutionStatus.SUCCEEDED
        assert (root / "calls").read_text(encoding="utf-8") == "render\n"

        selector = {"server_id": "renderer", "tool_name": "render"}
        assert observed == [("TOOL_CALL_STARTED", selector), ("TOOL_CALL_FINISHED", selector)]
        trace = await runtime.history.trace(execution_id, principal=principal)
        model_tool = (root / "model-tool").read_text(encoding="utf-8")
        assert [
            (item.payload.get("kind"), item.payload.get("tool_name"), item.payload.get("mcp_selector"))
            for item in trace.items if item.payload.get("tool_call_id") == call_id
        ] == [("TOOL_CALL", model_tool, selector), ("TOOL_RESULT", model_tool, selector)]
        history = await runtime.history.history(execution_id, principal=principal, tool_call_id=call_id)
        assert [(item.item_kind, item.mcp_selector, item.content_included) for item in history.items] == [
            ("tool_call", selector, False), ("tool_result", selector, False),
        ]


def test_mcp_selector_survives_process_exit_before_tool_dispatch(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "tests.ai.test_mcp_selector_recovery", str(tmp_path)]
    original = subprocess.run([*command, "original"], capture_output=True, text=True, timeout=30)
    assert original.returncode == 73, original.stdout + original.stderr
    assert not (tmp_path / "calls").exists()
    recovered = subprocess.run([*command, "recover"], capture_output=True, text=True, timeout=30)
    assert recovered.returncode == 0, recovered.stdout + recovered.stderr


@pytest.mark.parametrize("selector", [None, "mcp:invalid", "mcp:renderer:*", "mcp:other:render"])
def test_trace_does_not_relabel_unidentified_calls(selector: str | None) -> None:
    name = _model_tool_name("renderer", "render")
    event = StepEvent(
        "run", "TOOL_CALL_STARTED", 1, tool_call_id="call", tool_name=name,
        metadata={} if selector is None else {TOOL_MCP_SELECTOR_METADATA_KEY: selector},
    )
    payload = project_trace_payload(event, agent_run_seq=1, depth=0)
    assert payload is not None and payload["tool_name"] == name
    assert "mcp_selector" not in payload


if __name__ == "__main__":
    asyncio.run(_run(Path(sys.argv[1]), recover=sys.argv[2] == "recover"))
