#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Required error-contract matrix coverage."""

import json
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from linktools.ai.core import (
    ExecutionDeltaType,
    ExecutionEventType,
    ExecutionLineageKind,
    ExecutionStatus,
    JsonValue,
    Page,
    Principal,
    ResourceKind,
    ResourceRef,
    StructuredRedactor,
    TaskStatus,
    UsageMetrics,
)
from linktools.ai.agent._model_resolver import _ModelResolver
from linktools.ai.capability import ToolCallFailed
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ExecutionManager

from linktools.ai.execution import ExecutionResult, ExecutionStreamEvent, ExecutionTreeEvent
from linktools.ai.observe import WaitResult
from linktools.ai.runtime._agent_executor import (
    DurableBoundary,
    _execution_error,
    _map_event,
)
from linktools.ai.runtime._execution import (
    DefaultExecutionService,
    _ExecutionRuntimeBridge,
)
from linktools.ai.task.engine._runner import _execution_failure
from linktools.ai.runtime._subagent import SubagentDispatcher
from linktools.ai.storage import StoragePath
from linktools.ai.task import (
    DefaultTaskGraphService,
    TaskEvent,
    TaskEventType,
    TaskGraphState,
    TaskNode,
    TaskNodeView,
)
from linktools.cli import CommandError
from linktools.commands.ai._output import emit_result
from pydantic_ai.exceptions import (
    ConcurrencyLimitExceeded,
    ContentFilterError,
    ModelAPIError,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import FunctionToolResultEvent, ToolReturnPart
from pydantic_ai.usage import RunUsage, UsageLimits


def _map(error: Exception) -> AIError:
    return _execution_error(
        error,
        usage_limits=UsageLimits(),
        run_usage=RunUsage(),
    )


def _failed_result(
    execution_id: str = "execution",
    *,
    code: ErrorCode = ErrorCode.MODEL_RATE_LIMITED,
    details: "dict[str, JsonValue] | None" = None,
) -> ExecutionResult:
    return ExecutionResult(
        execution_id,
        ExecutionStatus.FAILED,
        None,
        UsageMetrics(),
        code.value,
        details or {"provider": "test"},
    )


@pytest.mark.parametrize(
    ("error", "expected", "retryable"),
    [
        (ModelAPIError("model", "provider failed"), ErrorCode.MODEL_API_ERROR, False),
        (ContentFilterError("filtered"), ErrorCode.MODEL_CONTENT_FILTERED, False),
        (
            UnexpectedModelBehavior("invalid response"),
            ErrorCode.MODEL_RESPONSE_INVALID,
            False,
        ),
        (
            ConcurrencyLimitExceeded("queue full"),
            ErrorCode.EXECUTION_CONCURRENCY_LIMIT_EXCEEDED,
            True,
        ),
    ],
)
def test_pydantic_execution_errors_have_stable_domain_codes(
    error: Exception,
    expected: ErrorCode,
    retryable: bool,
) -> None:
    mapped = _map(error)
    assert mapped.code is expected
    assert mapped.retryable is retryable


def test_non_ai_redaction_error_is_internal_without_message_leak() -> None:
    safe = StructuredRedactor().safe_error(
        RuntimeError("secret failure text"),
        operation_id="operation",
    )
    assert safe.code == ErrorCode.INTERNAL_ERROR.value
    assert safe.retryable is False
    assert safe.operation_id == "operation"
    assert safe.safe_details == {}
    assert "secret failure text" not in str(safe)


def test_unknown_model_route_has_stable_connection_error() -> None:
    with pytest.raises(AIError) as error:
        _ModelResolver({}).resolve("missing")
    assert error.value.code is ErrorCode.MODEL_CONNECTION_NOT_FOUND


def test_tool_retry_event_uses_stable_retry_code() -> None:
    emission = _map_event(
        FunctionToolResultEvent(
            part=ToolReturnPart(
                content="retry",
                outcome="retried",
                tool_name="tool",
                tool_call_id="call",
            )
        )
    )
    assert isinstance(emission, DurableBoundary)
    assert emission.payload["error_code"] == ErrorCode.TOOL_RETRY_REQUIRED.value


def test_local_task_child_error_contract_is_preserved() -> None:
    failure = _execution_failure(_failed_result(details={"status_code": 429}))
    assert failure.code is ErrorCode.MODEL_RATE_LIMITED
    assert failure.safe_details == {"status_code": 429}


@pytest.mark.asyncio
async def test_subagent_result_preserves_child_error_contract() -> None:
    result = _failed_result(details={"status_code": 429, "reason": "rate_limited", "body": "private response body"})
    dispatcher = SubagentDispatcher(None, None, None)
    with pytest.raises(ToolCallFailed) as raised:
        await dispatcher._format_child_result(
            result, "reviewer", principal=Principal("operator", "tenant"), parent_execution_id="parent",
            invocation_id="delegate",
        )

    payload = raised.value.content
    assert isinstance(payload, dict)
    assert set(payload) == {"execution_id", "status", "error_code", "error"}
    assert payload["execution_id"] == result.execution_id
    assert payload["status"] == "FAILED"
    assert payload["error_code"] == ErrorCode.MODEL_RATE_LIMITED.value
    assert isinstance(message := payload["error"], str)
    assert "rate_limited" in message and "private response body" not in message


def test_invalid_storage_path_has_stable_code() -> None:
    with pytest.raises(AIError) as error:
        StoragePath.parse("../outside")
    assert error.value.code is ErrorCode.STORAGE_PATH_INVALID


@pytest.mark.parametrize(
    ("code", "retryable"),
    [
        (ErrorCode.INTERNAL_ERROR, False),
        (ErrorCode.MODEL_API_ERROR, False),
        (ErrorCode.MODEL_REQUEST_REJECTED, False),
        (ErrorCode.MODEL_RATE_LIMITED, True),
        (ErrorCode.MODEL_TIMEOUT, True),
        (ErrorCode.MODEL_UNAVAILABLE, True),
        (ErrorCode.MODEL_RESPONSE_INVALID, False),
        (ErrorCode.MODEL_CONTENT_FILTERED, False),
        (ErrorCode.EXECUTION_CONCURRENCY_LIMIT_EXCEEDED, True),
        (ErrorCode.EXECUTION_NOT_READY, True),
        (ErrorCode.EXECUTION_WAIT_TIMEOUT, True),
        (ErrorCode.TASK_WAIT_TIMEOUT, True),
        (ErrorCode.WAIT_TIMEOUT, True),
        (ErrorCode.TOOL_RETRY_REQUIRED, False),
        (ErrorCode.TOOL_EXECUTION_FAILED, False),
        (ErrorCode.ASSET_NOT_FOUND, False),
        (ErrorCode.STORAGE_PATH_INVALID, False),
    ],
)
def test_error_codes_have_fixed_retryability(code: ErrorCode, retryable: bool) -> None:
    assert AIError(code, safe_details={"phase": "fault_injection"}).retryable is retryable


@pytest.mark.asyncio
async def test_execution_result_before_terminal_is_not_ready() -> None:
    service = object.__new__(DefaultExecutionService)
    service._manager = ExecutionManager(SimpleNamespace(), _AllowAll())

    async def load_authorized(
        execution_id: str,
        principal: Principal,
        action: object,
    ) -> object:
        del execution_id, principal, action
        return SimpleNamespace(status=ExecutionStatus.STARTED)

    service._manager.load_result_authorized = load_authorized  # type: ignore[method-assign]
    principal = Principal("principal", "tenant", "service")
    with pytest.raises(AIError) as error:
        await DefaultExecutionService.result.__wrapped__(
            service,
            "execution",
            principal=principal,
        )
    assert error.value.code is ErrorCode.EXECUTION_NOT_READY


@pytest.mark.asyncio
async def test_execution_wait_timeout_has_stable_code() -> None:
    service = object.__new__(DefaultExecutionService)
    service._retained_publication = None

    async def inspect(execution_id: str, *, principal: Principal) -> object:
        del execution_id, principal
        return SimpleNamespace(status=ExecutionStatus.STARTED)

    service.inspect = inspect  # type: ignore[method-assign]

    async def load_authorized(
        execution_id: str, principal: Principal, action: object
    ) -> object:
        del principal, action
        return SimpleNamespace(
            execution_id=execution_id, status=ExecutionStatus.STARTED
        )

    service._manager = SimpleNamespace(load_result_authorized=load_authorized)
    service._runtime_bridge = _ExecutionRuntimeBridge()
    service._live_broker = SimpleNamespace(
        abandon_prepared_local_producer=lambda _execution_id: None
    )
    principal = Principal("principal", "tenant", "service")
    with pytest.raises(AIError) as error:
        await DefaultExecutionService.wait.__wrapped__(
            service,
            "execution",
            principal=principal,
            timeout_seconds=0.01,
        )
    assert error.value.code is ErrorCode.EXECUTION_WAIT_TIMEOUT


class _AllowAll:
    async def authorize(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


class _RunningTasks:
    async def get_header(self, graph_id: str, *, tenant_id: str) -> ResourceRef:
        return ResourceRef(ResourceKind.TASK_GRAPH, graph_id, tenant_id)

    async def get_graph(self, graph_id: str, *, tenant_id: str) -> object:
        del graph_id, tenant_id
        return SimpleNamespace(status=TaskStatus.RUNNING)

    async def graph_state(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskGraphState:
        del tenant_id
        node = TaskNode("node")
        state = TaskNodeView(
            graph_id,
            node.node_id,
            (),
            TaskStatus.READY,
            None,
            0,
            None,
            None,
            None,
            None,
        )
        return TaskGraphState(
            graph_id,
            TaskStatus.PENDING,
            (node,),
            (state,),
        )

    async def latest_event(
        self,
        graph_id: str,
        *,
        tenant_id: str,
    ) -> TaskEvent:
        del graph_id, tenant_id
        return TaskEvent(
            1,
            "graph",
            2,
            TaskEventType.NODE_CHANGED,
            datetime.now(timezone.utc),
            TaskStatus.RUNNING,
            TaskStatus.READY,
            "node",
            "worker",
            1,
        )

    async def list_events(
        self,
        graph_id: str,
        *,
        tenant_id: str,
        after_event_seq: int,
        limit: int,
    ) -> Page[TaskEvent]:
        del graph_id, tenant_id, after_event_seq, limit
        return Page(())


@pytest.mark.asyncio
async def test_task_wait_timeout_has_stable_code() -> None:
    persistence = SimpleNamespace(tasks=_RunningTasks())
    service = DefaultTaskGraphService(persistence, _AllowAll())  # type: ignore[arg-type]
    principal = Principal("principal", "tenant", "service")
    with pytest.raises(AIError) as error:
        await service.wait(
            "graph",
            principal=principal,
            timeout_seconds=0.01,
        )
    assert error.value.code is ErrorCode.TASK_WAIT_TIMEOUT


class _ResultExecution:
    def __init__(self, result: ExecutionResult) -> None:
        self._result = result

    async def wait(self) -> WaitResult[ExecutionResult]:
        return WaitResult(self._result, None)

    def stream(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("JSON result path must not scan execution events")


class _ResultAgent:
    def __init__(self, result: ExecutionResult) -> None:
        self._result = result

    def session(self, session_id: str) -> "_ResultAgent":
        assert session_id == "session"
        return self

    async def start(
        self,
        prompt: str,
        *,
        planning: bool,
        thinking: bool,
    ) -> _ResultExecution:
        del prompt, planning, thinking
        return _ResultExecution(self._result)


class _ResultRuntime:
    sessions = SimpleNamespace(_uses_turn_sessions=False)

    def __init__(self, result: ExecutionResult) -> None:
        self._agent = _ResultAgent(result)

    @property
    def agents(self) -> "_ResultRuntime":
        return self

    def get(self) -> _ResultAgent:
        return self._agent


class _StreamingExecution:
    execution_id = "streaming-execution"

    def watch(
        self,
        *,
        include_content: bool = False,
    ) -> AsyncIterator[ExecutionTreeEvent]:
        assert include_content is True

        async def events() -> AsyncIterator[ExecutionTreeEvent]:
            for sequence, event_type, payload in (
                (
                    1,
                    ExecutionDeltaType.ASSISTANT_TEXT_DELTA.value,
                    {"text": "hello"},
                ),
                (2, ExecutionEventType.EXECUTION_SUCCEEDED.value, {}),
            ):
                yield ExecutionTreeEvent(
                    self.execution_id,
                    "agent",
                    ExecutionLineageKind.RUN,
                    None,
                    self.execution_id,
                    None,
                    0,
                    ExecutionStreamEvent(
                        self.execution_id,
                        sequence,
                        event_type,
                        payload,
                    ),
                )

        return events()

    async def wait(self) -> WaitResult[ExecutionResult]:
        return WaitResult(ExecutionResult(
            self.execution_id,
            ExecutionStatus.SUCCEEDED,
            {"text": "hello"},
            UsageMetrics(),
        ), None)


class _StreamingAgent:
    def session(self, session_id: str) -> "_StreamingAgent":
        assert session_id == "session"
        return self

    async def start(
        self,
        prompt: str,
        *,
        planning: bool,
        thinking: bool,
    ) -> _StreamingExecution:
        del prompt, planning, thinking
        return _StreamingExecution()


class _StreamingRuntime:
    sessions = SimpleNamespace(_uses_turn_sessions=False)

    @property
    def agents(self) -> "_StreamingRuntime":
        return self

    def get(self) -> _StreamingAgent:
        return _StreamingAgent()


@pytest.mark.asyncio
async def test_cli_json_failed_result_uses_result_contract_without_event_scan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runtime = _ResultRuntime(_failed_result(details={"status_code": 429}))
    with pytest.raises(CommandError):
        await emit_result(
            runtime,  # type: ignore[arg-type]
            "prompt",
            "session",
            True,
            False,
            False,
        )
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["error_code"] == ErrorCode.MODEL_RATE_LIMITED.value
    assert payload["safe_error_details"] == {"status_code": 429}


@pytest.mark.asyncio
async def test_cli_json_success_result_uses_result_contract_without_event_scan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = ExecutionResult(
        "successful-execution",
        ExecutionStatus.SUCCEEDED,
        {"text": "done"},
        UsageMetrics(),
        None,
        {},
    )
    exit_code = await emit_result(
        _ResultRuntime(result),  # type: ignore[arg-type]
        "prompt",
        "session",
        True,
        False,
        False,
    )

    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["execution_id"] == "successful-execution"
    assert payload["status"] == ExecutionStatus.SUCCEEDED.value
    assert payload["output"] == {"text": "done"}
    assert payload["error_code"] is None
    assert payload["safe_error_details"] == {}


@pytest.mark.asyncio
async def test_cli_streaming_uses_execution_handle(
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = await emit_result(
        _StreamingRuntime(),  # type: ignore[arg-type]
        "prompt",
        "session",
        False,
        False,
        False,
    )
    assert result == 0
    assert capsys.readouterr().out == "hello\n"
