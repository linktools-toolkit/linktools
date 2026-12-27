#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACP uses authorized session admission, prompt-scoped cancellation and committed history."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from linktools.ai.acp import ACPAgent
from linktools.ai.core import ExecutionDeltaType, ExecutionEventType, ExecutionStatus, Principal
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.session import ToolProcessItem


@pytest.mark.asyncio
async def test_acp_cancel_during_admission_targets_only_the_prompt_its_connection_owns(monkeypatch: pytest.MonkeyPatch) -> None:
    acp = pytest.importorskip("acp")
    started, admission_released, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    principal = Principal("caller", "tenant")
    connection = SimpleNamespace(session_update=AsyncMock())

    async def cancel_execution(**kwargs):
        assert not kwargs.get("force", False)
        finished.set()

    async def wait(**kwargs):
        await finished.wait()
        return SimpleNamespace(result=SimpleNamespace(status=ExecutionStatus.CANCELLED), observation_error=None)

    execution = SimpleNamespace(execution_id="owned", wait=wait, cancel=AsyncMock(side_effect=cancel_execution))

    async def start(*args, **kwargs):
        started.set()
        await admission_released.wait()
        return execution

    async def admit(_runtime, *args, **kwargs):
        return await start(*args, **kwargs)

    monkeypatch.setattr("linktools.ai.acp.start_bound_execution", admit)
    runtime = SimpleNamespace(sessions=SimpleNamespace(_uses_turn_sessions=False))
    agent, other = ACPAgent(runtime, principal=principal), ACPAgent(runtime, principal=principal)
    agent.on_connect(connection)
    other.on_connect(SimpleNamespace(session_update=AsyncMock()))
    for instance in (agent, other):
        await instance.initialize(acp.PROTOCOL_VERSION)

    prompt = asyncio.create_task(agent.prompt("session", [SimpleNamespace(text="hi")]))
    try:
        await asyncio.wait_for(started.wait(), 1)
        await other.cancel("session")
        execution.cancel.assert_not_awaited()
        cancel = asyncio.create_task(agent.cancel("session"))
        await asyncio.sleep(0)
        assert not cancel.done()
        admission_released.set()
        await asyncio.wait_for(cancel, 1)
        assert (await asyncio.wait_for(prompt, 1)).stop_reason == "cancelled"
        await agent.cancel("session")
        execution.cancel.assert_awaited_once()
    finally:
        admission_released.set()
        finished.set()
        await asyncio.gather(prompt, return_exceptions=True)


@pytest.mark.asyncio
async def test_acp_admission_busy_is_a_safe_protocol_error(monkeypatch: pytest.MonkeyPatch) -> None:
    acp = pytest.importorskip("acp")
    error = AIError(ErrorCode.SESSION_BUSY, "private provider error", safe_details={"owner": "other execution"})
    start = AsyncMock(side_effect=error)
    async def admit(_runtime, *args, **kwargs):
        return await start(*args, **kwargs)

    monkeypatch.setattr("linktools.ai.acp.start_bound_execution", admit)
    agent = ACPAgent(SimpleNamespace(sessions=SimpleNamespace(_uses_turn_sessions=False)), principal=Principal("caller", "tenant"))
    await agent.initialize(acp.PROTOCOL_VERSION)
    with pytest.raises(acp.RequestError) as failed:
        await agent.prompt("session", [SimpleNamespace(text="hi")])
    assert str(failed.value) == "Session busy"
    assert failed.value.data["code"] == "SESSION_BUSY"
    assert failed.value.data["safe_details"] == {}
    await agent.cancel("session")
    start.assert_awaited_once()


@pytest.mark.asyncio
async def test_acp_preserves_safe_durable_fault_context(monkeypatch: pytest.MonkeyPatch) -> None:
    acp = pytest.importorskip("acp")
    result = SimpleNamespace(
        status=ExecutionStatus.FAILED, error_code=ErrorCode.MODEL_RESPONSE_INVALID.value,
        safe_error_details={"phase": "model_response", "reason": "provider_response_empty",
                            "provider_body": "private response", "exception_type": "private text"},
    )
    wait = AsyncMock(return_value=SimpleNamespace(result=result, observation_error=None))
    execution = SimpleNamespace(execution_id="execution", wait=wait)
    monkeypatch.setattr("linktools.ai.acp.start_bound_execution", AsyncMock(return_value=execution))
    agent = ACPAgent(SimpleNamespace(sessions=SimpleNamespace(_uses_turn_sessions=False)), principal=Principal("caller", "tenant"))
    await agent.initialize(acp.PROTOCOL_VERSION)
    with pytest.raises(acp.RequestError) as failed:
        await agent.prompt("session", [SimpleNamespace(text="hi")])
    assert failed.value.data["code"] == ErrorCode.MODEL_RESPONSE_INVALID.value
    assert failed.value.data["safe_details"] == {
        "phase": "model_response", "reason": "provider_response_empty", "execution_id": "execution",
    }
    assert failed.value.data["operation_id"]
    assert "private" not in str(failed.value.data)


@pytest.mark.asyncio
async def test_acp_load_replays_only_committed_public_history_in_turn_order(tmp_path) -> None:
    acp = pytest.importorskip("acp")
    from linktools.ai.workspace import Workspace

    workspace = Workspace(tmp_path, {})
    principal = Principal("caller", "tenant")

    def turn(text, *, committed=True, process=()):
        return SimpleNamespace(
            conversation_committed=committed, process=process, execution_id=f"execution-{text}",
            user_input={"version": 1, "prompt": {"kind": "text", "text": text}},
            items=(
                SimpleNamespace(item_kind="thinking", content=f"  SDK thought {text}  "),
                SimpleNamespace(item_kind="tool_call", tool_call_id="c-1", content="private input"),
                SimpleNamespace(item_kind="tool_result", content="private result"),
                SimpleNamespace(item_kind="assistant", content=f"reply {text}"),
            ),
        )

    async def session_detail(session_id, *, principal, cursor):
        assert session_id == "session" and principal == expected_principal
        if cursor is None:
            page = SimpleNamespace(items=(turn("new"), turn("uncommitted", committed=False)), next_cursor="older")
        else:
            assert cursor == "older"
            page = SimpleNamespace(items=(turn("old", process=(ToolProcessItem("tool:c-1", "search", "SUCCEEDED"),)),),
                                   next_cursor=None)
        return SimpleNamespace(session=SimpleNamespace(cwd=None), timeline=page)

    expected_principal = principal
    agent = ACPAgent(SimpleNamespace(sessions=SimpleNamespace(_uses_turn_sessions=False),
                                             history=SimpleNamespace(session_detail=session_detail)),
                     principal=principal, workspace=workspace)
    connection = SimpleNamespace(session_update=AsyncMock())
    agent.on_connect(connection)
    await agent.initialize(acp.PROTOCOL_VERSION)
    await agent.load_session(str(workspace.root), "session")

    updates = [request.args[1] for request in connection.session_update.await_args_list]
    assert [value.session_update for value in updates] == [
        "user_message_chunk", "agent_thought_chunk", "tool_call", "agent_message_chunk",
        "user_message_chunk", "agent_thought_chunk", "agent_message_chunk",
    ]
    assert [value.content.text for value in updates if hasattr(value.content, "text")] == [
        "old", "  SDK thought old  ", "reply old", "new", "  SDK thought new  ", "reply new",
    ]
    assert (updates[2].tool_call_id, updates[2].title, updates[2].status) == ("execution-old:c-1", "search", "completed")
    assert all("private" not in value.model_dump_json() for value in updates)


@pytest.mark.asyncio
async def test_acp_prompt_streams_sdk_thinking_and_tool_status_without_private_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    acp = pytest.importorskip("acp")

    async def wait(*, on_event, **kwargs):
        for event_type, payload in (
            (ExecutionDeltaType.ASSISTANT_THINKING_DELTA, {"text": "  SDK thought  ", "signature": "private"}),
            (ExecutionEventType.TOOL_CALL_STARTED, {"call_id": "c-1", "tool_name": "search", "args": "private"}),
            (ExecutionEventType.TOOL_CALL_FINISHED, {
                "call_id": "c-1", "tool_name": "search", "status": "SUCCEEDED", "result": "private",
            }),
            (ExecutionDeltaType.ASSISTANT_TEXT_DELTA, {"text": "public"}),
        ):
            await on_event(SimpleNamespace(depth=0, execution_id="execution",
                                           event=SimpleNamespace(event_type=event_type.value, payload=payload)))
        return SimpleNamespace(result=SimpleNamespace(status=ExecutionStatus.SUCCEEDED), observation_error=None)

    start = AsyncMock(return_value=SimpleNamespace(execution_id="execution", wait=wait))
    async def admit(_runtime, *args, **kwargs):
        return await start(*args, **kwargs)

    monkeypatch.setattr("linktools.ai.acp.start_bound_execution", admit)
    agent = ACPAgent(SimpleNamespace(sessions=SimpleNamespace(_uses_turn_sessions=False)), principal=Principal("caller", "tenant"))
    connection = SimpleNamespace(session_update=AsyncMock())
    agent.on_connect(connection)
    await agent.initialize(acp.PROTOCOL_VERSION)
    await agent.prompt("session", [SimpleNamespace(text="hi")])
    updates = [request.args[1] for request in connection.session_update.await_args_list]
    assert [value.session_update for value in updates] == [
        "agent_thought_chunk", "tool_call", "tool_call_update", "agent_message_chunk",
    ]
    assert updates[0].content.text == "  SDK thought  "
    assert (updates[1].tool_call_id, updates[1].status, updates[2].status) == ("execution:c-1", "in_progress", "completed")
    assert updates[3].content.text == "public"
    assert all("private" not in value.model_dump_json() for value in updates)


@pytest.mark.asyncio
async def test_embedded_acp_without_workspace_keeps_logical_directories(tmp_path: Path) -> None:
    acp = pytest.importorskip("acp")
    from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart

    from linktools.ai.workspace import Workspace
    from linktools.commands.ai._common import _open_local_runtime

    from ._runtime_test_helpers import _Models, _UsageFunctionModel

    workspace = Workspace.initialize(tmp_path)
    (tmp_path / "nested").mkdir()
    model = _Models(_UsageFunctionModel(lambda _messages, _info: ModelResponse(parts=[
        ThinkingPart("  SDK thought  ", signature="not-for-client"), TextPart("answer"),
    ])))
    async with _open_local_runtime(workspace, model=model) as local:
        runtime = local.runtime
        agent = ACPAgent(runtime, principal=runtime.default_principal)
        connection = SimpleNamespace(session_update=AsyncMock())
        agent.on_connect(connection)
        capabilities = (await agent.initialize(acp.PROTOCOL_VERSION)).agent_capabilities
        assert capabilities.load_session and capabilities.session_capabilities.list is not None

        session_id = (await agent.new_session("nested")).session_id
        sessions = (await agent.list_sessions("nested")).sessions
        assert [(item.session_id, item.cwd) for item in sessions] == [(session_id, "nested")]
        assert not (await agent.list_sessions("other")).sessions

        assert (await agent.prompt(session_id, [SimpleNamespace(text="question")])).stop_reason == "end_turn"
        live = [notice.args[1] for notice in connection.session_update.await_args_list]
        assert [(notice.session_update, notice.content.text) for notice in live] == [
            ("agent_thought_chunk", "  SDK thought  "), ("agent_message_chunk", "answer"),
        ]
        assert all("not-for-client" not in notice.model_dump_json() for notice in live)

        connection.session_update.reset_mock()
        await agent.load_session("nested", session_id)
        saved = [notice.args[1] for notice in connection.session_update.await_args_list]
        assert [(notice.session_update, notice.content.text) for notice in saved] == [
            ("user_message_chunk", "question"),
            ("agent_thought_chunk", "  SDK thought  "),
            ("agent_message_chunk", "answer"),
        ]
        assert all("not-for-client" not in notice.model_dump_json() for notice in saved)

        fork_id = (await agent.fork_session(session_id, "nested")).session_id
        assert {item.session_id for item in (await agent.list_sessions("nested")).sessions} == {session_id, fork_id}


@pytest.mark.asyncio
async def test_acp_native_prompt_streams_only_its_canonical_turn() -> None:
    acp = pytest.importorskip("acp")
    principal = Principal("caller", "tenant")
    subscription = []
    connection = SimpleNamespace(session_update=AsyncMock())

    def subscribe(session_id, callback):
        assert session_id == "shared-session"
        subscription.append(callback)
        return subscription.clear

    async def start_turn(session_id, text, **kwargs):
        assert session_id == "shared-session" and text == "hi" and kwargs["principal"] == principal
        request_id = kwargs["idempotency_key"]
        assert len(request_id) == 12 and request_id.isascii()
        # Simulate producer emissions during admission, before the caller
        # receives its turn ID, including a delayed frame for another turn.
        for turn_id, kind, value in [
            ("previous", "text", "not mine"),
            ("canonical-turn", "thinking", "considering"),
            ("canonical-turn", "text", "answer"),
        ]:
            subscription[0]({"type": "delta", "turn_id": turn_id, "delta_kind": kind, "text": value})
        subscription[0]({"type": "terminal", "turn_id": "canonical-turn", "state": "succeeded",
                         "output": {"text": "answer"}})
        return SimpleNamespace(key=SimpleNamespace(turn_id="canonical-turn"))

    runtime = SimpleNamespace(
        sessions=SimpleNamespace(
            _uses_turn_sessions=True, start_turn=start_turn, observe_turn_session=subscribe,
        ),
        history=SimpleNamespace(turn_result=AsyncMock()),
    )
    agent = ACPAgent(runtime, principal=principal)
    agent.on_connect(connection)
    await agent.initialize(acp.PROTOCOL_VERSION)
    response = await agent.prompt("shared-session", [SimpleNamespace(text="hi")])

    assert response.stop_reason == "end_turn"
    updates = [call.args[1] for call in connection.session_update.await_args_list]
    assert [update.content.text for update in updates] == ["considering", "answer"]
    assert subscription == []
    runtime.history.turn_result.assert_not_awaited()


@pytest.mark.asyncio
async def test_acp_native_preview_reset_does_not_append_a_replacement_to_partial_text() -> None:
    acp = pytest.importorskip("acp")
    principal = Principal("caller", "tenant")
    subscription = []
    connection = SimpleNamespace(session_update=AsyncMock())

    def subscribe(_session_id, callback):
        subscription.append(callback)
        return subscription.clear

    async def start_turn(_session_id, _prompt, **_kwargs):
        async def produce():
            asyncio.get_running_loop().call_soon(
                subscription[0], {"type": "preview_reset", "turn_id": "turn", "model_key": "model:1:1", "attempt": 1},
            )
            asyncio.get_running_loop().call_soon(
                subscription[0], {"type": "terminal", "turn_id": "turn", "state": "succeeded",
                                  "output": {"text": "canonical"}},
            )
        subscription[0]({"type": "delta", "turn_id": "turn", "delta_kind": "text", "text": "partial"})
        await produce()
        return SimpleNamespace(key=SimpleNamespace(turn_id="turn"))

    runtime = SimpleNamespace(
        sessions=SimpleNamespace(_uses_turn_sessions=True, start_turn=start_turn, observe_turn_session=subscribe),
        history=SimpleNamespace(turn_result=AsyncMock()),
    )
    agent = ACPAgent(runtime, principal=principal)
    agent.on_connect(connection)
    await agent.initialize(acp.PROTOCOL_VERSION)
    with pytest.raises(acp.RequestError) as caught:
        await agent.prompt("session", [SimpleNamespace(text="hello")])

    assert caught.value.data["code"] == "SESSION_HISTORY_UNAVAILABLE"
    assert [call.args[1].content.text for call in connection.session_update.await_args_list] == ["partial"]
    runtime.history.turn_result.assert_not_awaited()
