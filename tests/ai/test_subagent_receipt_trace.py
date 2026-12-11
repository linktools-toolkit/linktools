"""Receipt summaries on the real Runtime Session Trace read path."""

import json

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturn, ToolReturnPart
import pytest

from linktools.ai.capability import AgentContext, SessionCapability, ToolCallFailed, TraceCapability
from linktools.ai.core import TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime._subagent import SubagentDispatcher

from ._runtime_test_helpers import _Models, _UsageFunctionModel, configure_execution, native_checkpoint, _wait_for_committed


class _HostAuth(TenantAuthorizationPolicy):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("typed", "failed", "session"),
    [(False, False, True), (False, True, True), (True, False, True), (True, True, True),
     (True, False, False), (True, True, False)],
)
async def test_trace_only_summarizes_registered_subagent_receipt(tmp_path, monkeypatch, typed, failed, session):
    namespace = "receipt"
    expected_name = "delegate_task__reader" if typed else "delegate_task"
    ordinary_name = "delegate_task__ordinary"
    summary = {
        "delivery": {"requested": 3, "delivered": 2},
        "delivery_status": "PARTIAL_SUCCESS",
        "business_status": {"code": "fixture.partial"},
    }
    coverage = {**summary, "business_status": {"code": "fixture.partial", "private": "NEVER_VISIBLE"}}

    # Add synthetic host coverage to the genuine daemon result. The Runtime
    # still launches, waits, records, and projects the real child and receipt.
    wait_child = SubagentDispatcher._wait_child

    async def wait_with_coverage(self, *args, **kwargs):
        try:
            return {**await wait_child(self, *args, **kwargs), **coverage}
        except ToolCallFailed as error:
            assert failed and error.details["status"] == "FAILED"
            raise ToolCallFailed(error.message, details={**error.details, **coverage}) from error

    monkeypatch.setattr(SubagentDispatcher, "_wait_child", wait_with_coverage)
    child_requests = []

    async def child(messages, info):
        child_requests.append(True)
        if failed:
            raise AIError(ErrorCode.TOOL_EXECUTION_FAILED)
        return ModelResponse(parts=[TextPart("Child answer")])

    async def ordinary(_context: AgentContext[None]) -> ToolReturn:
        receipt = {"status": "FAILED" if failed else "SUCCEEDED", "execution_id": "not-a-child", **coverage}
        if failed:
            raise ToolCallFailed("Ordinary tool failed", details=receipt)
        return ToolReturn(receipt, metadata={"linktools.ai.delegate_result": json.dumps(coverage)})

    async def parent(messages, info):
        returns = {part.tool_call_id: part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart)}
        if returns:
            assert set(returns) == {"delegate", "ordinary"}
            assert returns["delegate"]["business_status"] == returns["ordinary"]["business_status"]
            return ModelResponse(parts=[TextPart("Parent answer")])
        arguments = {"task": "Read fixture", **({"record_id": "sample"} if typed else {"id": "reader"})}
        return ModelResponse(parts=[
            ToolCallPart(expected_name, arguments, "delegate"),
            ToolCallPart(ordinary_name, {}, "ordinary"),
        ])

    def features():
        configured = RuntimeFeatures(namespace)
        configure_execution(configured, retain_history=True)
        configured.capability(TraceCapability(), scope="runtime")
        if session:
            configured.capability(SessionCapability(checkpoints=True), scope="runtime")
        else:
            configured.capability(native_checkpoint(), scope="runtime")
        return configured

    storage = PersistenceStorage.from_root(tmp_path / "state")
    writer = features()
    writer.model("default", _Models(_UsageFunctionModel(parent)))
    writer.model("reader", _Models(_UsageFunctionModel(child)))
    writer.tool(ordinary, name=ordinary_name)
    writer.agent("default", allow_subagents=("reader",), allow_tools=(ordinary_name,), allow_skills=())
    schema = {"type": "object", "properties": {"record_id": {"type": "string"}}, "required": ["record_id"]}
    writer.agent("reader", model="reader", allow_subagents=(), allow_tools=(), allow_skills=(),
                 **({"input_schema": schema} if typed else {}))
    auth = _HostAuth()
    async with Persistence.open(namespace, storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=writer, authorization=auth,
    ) as runtime:
        principal = runtime.default_principal
        if session:
            await runtime.sessions.create_turn_session("demo", principal=principal)
            handle = await runtime.sessions.start_turn("demo", "Ask child", principal=principal,
                                                       agent="default", idempotency_key="one")
            turn_id = handle.key.turn_id
            result = await handle.wait_final(timeout_seconds=12)
            assert result.status.value == "SUCCEEDED"
            await _wait_for_committed(lambda: runtime.history.turn_trace("demo", turn_id, principal=principal),
                                      lambda trace: bool(trace.items))
        else:
            execution = await runtime.agents.get().start("Ask child")
            turn_id = execution.execution_id
            result = await execution.wait(timeout_seconds=12)
            assert result.result.status.value == "SUCCEEDED"

    async with Persistence.open(namespace, storage=storage) as persistence, Runtime.open(
        persistence=persistence, features=features(), authorization=auth,
    ) as reader:
        if session:
            trace = await reader.history.turn_trace("demo", turn_id, principal=principal, limit=200)
        else:
            trace = await reader.history.trace(turn_id, principal=principal, limit=200)
            history = await reader.history.history(turn_id, principal=principal, limit=200)
            receipts = {item.tool_call_id: item for item in history.items if item.item_kind == "tool_result"}
            assert receipts["delegate"].status == ("FAILED" if failed else "SUCCEEDED")
            assert receipts["delegate"].delegate_result == summary
            assert receipts["ordinary"].delegate_result is None
    terminal = {item.payload["tool_call_id"]: item.payload for item in trace.items
                if item.payload.get("kind") in {"TOOL_RESULT", "TOOL_ERROR"}}
    assert terminal["delegate"]["kind"] == ("TOOL_ERROR" if failed else "TOOL_RESULT")
    assert terminal["delegate"]["tool_name"] == expected_name
    assert terminal["delegate"]["delegate_result"] == summary
    assert "delegate_result" not in terminal["ordinary"]
    assert child_requests == [True]
