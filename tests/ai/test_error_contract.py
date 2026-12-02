#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stable error classification and propagation contracts."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest
from linktools.ai.agent import restore_output
from linktools.ai.core import ExecutionStatus, RedactionClass, StructuredRedactor, ToolOperationStatus, UsageMetrics
from linktools.ai.errors import AIError, ErrorCode, public_error_context
from linktools.ai.capability import ToolCallFailed, ToolCallRetry
from linktools.ai.execution import ExecutionResult, terminal_error
from linktools.ai.runtime._agent_executor import _close_workspace_backend, _execution_error
from linktools.ai.runtime._local import _secondary_execution_error
from linktools.ai.runtime._tool import RuntimeToolOperationBridge, ToolOperationRecord
from linktools.ai.storage import InMemoryObjectStore, ObjectRef, SqlObjectStore, StoredPayload, create_sql_storage_context
from openai import APIError as OpenAIAPIError
from pydantic_ai.exceptions import ModelHTTPError, RunCancelled
from pydantic_ai.usage import RunUsage, UsageLimits


def _map(error: Exception) -> AIError:
    return _execution_error(
        error,
        usage_limits=UsageLimits(),
        run_usage=RunUsage(),
    )


@pytest.mark.parametrize(
    ("status_code", "expected", "retryable"),
    [
        (400, ErrorCode.MODEL_REQUEST_REJECTED, False),
        (408, ErrorCode.MODEL_TIMEOUT, True),
        (429, ErrorCode.MODEL_RATE_LIMITED, True),
        (500, ErrorCode.MODEL_UNAVAILABLE, True),
        (503, ErrorCode.MODEL_UNAVAILABLE, True),
    ],
)
def test_model_http_errors_have_stable_domain_codes(
    status_code: int,
    expected: ErrorCode,
    retryable: bool,
) -> None:
    mapped = _map(
        ModelHTTPError(
            status_code=status_code,
            model_name="model",
            body={"secret": "provider body must not escape"},
            headers={"Retry-After": "3"} if status_code == 429 else None,
        )
    )
    assert mapped.code is expected
    assert mapped.retryable is retryable
    assert mapped.safe_details["status_code"] == status_code
    assert mapped.safe_details["model_name"] == "model"
    assert "secret" not in mapped.safe_details
    if status_code == 429:
        assert mapped.safe_details["retry_after"] == 3.0


def test_first_party_run_cancelled_is_an_execution_cancellation() -> None:
    mapped = _map(RunCancelled("cancelled by application"))
    assert mapped.code is ErrorCode.EXECUTION_CANCELLED
    assert mapped.retryable is False


def test_unknown_agent_exception_is_internal_not_storage() -> None:
    mapped = _map(RuntimeError("boom"))
    assert mapped.code is ErrorCode.INTERNAL_ERROR
    assert mapped.safe_details == {"phase": "agent_execution"}


def test_raw_openai_api_error_stays_in_model_domain_without_payload_leak() -> None:
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    mapped = _map(
        OpenAIAPIError(
            "provider secret",
            request=request,
            body={"secret": "provider body must not escape"},
        )
    )
    assert mapped.code is ErrorCode.MODEL_API_ERROR
    assert mapped.safe_details == {"phase": "model_api", "reason": "provider_sdk_error"}


def test_execution_result_enforces_terminal_error_contract() -> None:
    usage = UsageMetrics()
    succeeded = ExecutionResult(
        "success",
        ExecutionStatus.SUCCEEDED,
        {"ok": True},
        usage,
    )
    assert succeeded.error_code is None
    assert succeeded.safe_error_details == {}

    failed = ExecutionResult(
        "failed",
        ExecutionStatus.FAILED,
        None,
        usage,
        ErrorCode.MODEL_REQUEST_REJECTED.value,
        {"status_code": 400},
    )
    assert failed.error_code == ErrorCode.MODEL_REQUEST_REJECTED.value
    assert failed.safe_error_details == {"status_code": 400}

    cancelled = ExecutionResult(
        "cancelled",
        ExecutionStatus.CANCELLED,
        None,
        usage,
        ErrorCode.EXECUTION_CANCELLED.value,
    )
    assert cancelled.error_code == ErrorCode.EXECUTION_CANCELLED.value

    with pytest.raises(ValueError):
        ExecutionResult(
            "invalid",
            ExecutionStatus.FAILED,
            None,
            usage,
            ErrorCode.EXECUTION_CANCELLED.value,
        )
    unknown = ExecutionResult(
        "unknown",
        ExecutionStatus.FAILED,
        None,
        usage,
        "NOT_A_REAL_ERROR",
    )
    assert unknown.error_code == "NOT_A_REAL_ERROR"
    with pytest.raises(ValueError):
        ExecutionResult(
            "failed-with-output",
            ExecutionStatus.FAILED,
            {"unexpected": True},
            usage,
            ErrorCode.INTERNAL_ERROR.value,
        )
    with pytest.raises(ValueError):
        ExecutionResult(
            "cancelled-with-output",
            ExecutionStatus.CANCELLED,
            {"unexpected": True},
            usage,
            ErrorCode.EXECUTION_CANCELLED.value,
        )


def test_persisted_cancelled_execution_requires_explicit_cancel_code() -> None:
    class PersistedExecution:
        status = ExecutionStatus.CANCELLED
        error_code = None
        safe_error_details: tuple[tuple[str, object], ...] = ()

    with pytest.raises(AIError) as error:
        terminal_error(PersistedExecution())  # type: ignore[arg-type]
    assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_ai_error_rejects_non_json_safe_details() -> None:
    with pytest.raises(TypeError):
        AIError(ErrorCode.INTERNAL_ERROR, safe_details={"bad": object()})
    with pytest.raises(TypeError):
        AIError(ErrorCode.INTERNAL_ERROR, safe_details={1: "bad"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        AIError(ErrorCode.INTERNAL_ERROR, safe_details={"bad": float("nan")})
    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(ValueError):
        AIError(ErrorCode.INTERNAL_ERROR, safe_details={"bad": cycle})


def test_ai_error_copies_nested_safe_details() -> None:
    source = {"nested": [{"value": 1}]}
    error = AIError(ErrorCode.INTERNAL_ERROR, safe_details=source)
    source["nested"][0]["value"] = 2
    assert error.safe_details == {"nested": [{"value": 1}]}


def test_secondary_terminal_error_preserves_primary_contract() -> None:
    primary = AIError(
        ErrorCode.MODEL_REQUEST_REJECTED,
        safe_details={"status_code": 400},
    )
    secondary = AIError(
        ErrorCode.STORAGE_UNAVAILABLE,
        retryable=True,
        operation_id="terminal-write",
        safe_details={"phase": "commit"},
    )
    combined = _secondary_execution_error(secondary, primary)
    assert combined.code is ErrorCode.STORAGE_UNAVAILABLE
    assert combined.retryable is True
    assert combined.operation_id == "terminal-write"
    assert combined.safe_details == {
        "phase": "commit",
        "primary_error_code": ErrorCode.MODEL_REQUEST_REJECTED.value,
        "primary_safe_error_details": {"status_code": 400},
    }


def _tool_bridge() -> RuntimeToolOperationBridge:
    return RuntimeToolOperationBridge(
        None,  # type: ignore[arg-type]
        InMemoryObjectStore(),
        namespace="error-contract",
        tenant_id="tenant",
        execution_id="execution",
        agent_run_id="run",
        binding_digest="a" * 64,
        owner="worker",
        background_tasks=set(),

    )


def _failed_tool_record(
    *,
    error_code: str,
    error_payload: StoredPayload,
) -> ToolOperationRecord:
    now = datetime.now(timezone.utc)
    return ToolOperationRecord(
        tool_operation_id="operation",
        execution_id="execution",
        agent_run_id="run",
        tool_call_id="call",
        tool_name="tool",
        arguments_digest="c" * 64,
        binding_digest="a" * 64,
        replay_safe=True,
        status=ToolOperationStatus.FAILED,
        owner=None,
        fence=1,
        error_code=error_code,
        created_at=now,
        updated_at=now,
        error_payload=error_payload,
    )


def _unchecked_failed_tool_record(
    *,
    error_code: str,
    error_payload: StoredPayload,
) -> object:
    return SimpleNamespace(error_code=error_code, error_payload=error_payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("signal", "code", "kind"),
    (
        (
            ToolCallRetry("correct the target"),
            ErrorCode.TOOL_RETRY_REQUIRED.value,
            "tool_call_rejected",
        ),
        (
            ToolCallFailed("the call failed"),
            ErrorCode.TOOL_EXECUTION_FAILED.value,
            "tool_call_failed",
        ),
    ),
)
async def test_tool_error_codec_round_trips_linktools_signal(
    signal: ToolCallRetry | ToolCallFailed,
    code: str,
    kind: str,
) -> None:
    bridge = _tool_bridge()
    actual_code, payload = await bridge._error_payload(signal)
    assert actual_code == code
    value = json.loads(payload.decode().decode("utf-8"))
    assert value == {
        "version": 1,
        "kind": kind,
        "message": signal.message,
    }
    decoded = await bridge._decode_error(
        _failed_tool_record(error_code=actual_code, error_payload=payload)
    )
    assert type(decoded) is type(signal)
    assert decoded.message == signal.message


@pytest.mark.asyncio
async def test_tool_error_codec_rejects_non_signal_failure() -> None:
    bridge = _tool_bridge()
    with pytest.raises(TypeError):
        await bridge._error_payload(  # type: ignore[arg-type]
            AIError(ErrorCode.MODEL_RATE_LIMITED)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    (
        {"kind": "tool_call_rejected", "message": "retry"},
        {"version": 2, "kind": "tool_call_rejected", "message": "retry"},
    ),
)
async def test_tool_error_codec_rejects_missing_or_unknown_version(
    value: dict[str, object],
) -> None:
    bridge = _tool_bridge()
    with pytest.raises(AIError) as captured:
        await bridge._decode_error(
            _unchecked_failed_tool_record(
                error_code=ErrorCode.TOOL_RETRY_REQUIRED.value,
                error_payload=StoredPayload.inline_bytes(
                    json.dumps(value).encode("utf-8")
                ),
            )
        )
    assert captured.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


@pytest.mark.asyncio
async def test_tool_error_codec_rejects_malformed_or_mismatched_payload() -> None:
    bridge = _tool_bridge()
    for value, code in (
        (
            {
                "version": 1,
                "kind": "tool_call_rejected",
                "message": "retry",
                "extra": 1,
            },
            ErrorCode.TOOL_RETRY_REQUIRED.value,
        ),
        (
            {"version": 1, "kind": "tool_call_rejected", "message": "retry"},
            ErrorCode.TOOL_EXECUTION_FAILED.value,
        ),
    ):
        with pytest.raises(AIError) as captured:
            await bridge._decode_error(
                _unchecked_failed_tool_record(
                    error_code=code,
                    error_payload=StoredPayload.inline_bytes(
                        json.dumps(value).encode("utf-8")
                    ),
                )
            )
        assert captured.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


def test_failed_tool_record_requires_the_linktools_failure_contract() -> None:
    with pytest.raises(ValueError):
        _failed_tool_record(
            error_code=ErrorCode.MODEL_RATE_LIMITED.value,
            error_payload=StoredPayload.inline_bytes(b"{}"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    (
        StoredPayload.inline_json({"version": 1, "kind": "tool_call_rejected", "message": "retry"}),
        StoredPayload.inline_text('{"version":1,"kind":"tool_call_rejected","message":"retry"}'),
        StoredPayload.object(ObjectRef("runtime", "failure", "a" * 64, 1)),
    ),
)
async def test_tool_failure_requires_inline_byte_payload(payload: StoredPayload) -> None:
    with pytest.raises(ValueError):
        _failed_tool_record(
            error_code=ErrorCode.TOOL_RETRY_REQUIRED.value, error_payload=payload,
        )
    with pytest.raises(AIError) as captured:
        await _tool_bridge()._decode_error(
            _unchecked_failed_tool_record(
                error_code=ErrorCode.TOOL_RETRY_REQUIRED.value, error_payload=payload,
            )
        )
    assert captured.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR


@pytest.mark.parametrize("code", (
    ErrorCode.INTERNAL_ERROR, ErrorCode.STORAGE_COMMIT_UNKNOWN, ErrorCode.EXECUTION_START_UNKNOWN,
    ErrorCode.STORAGE_INTEGRITY_ERROR,
    ErrorCode.TOOL_EFFECT_UNKNOWN, ErrorCode.TASK_EFFECT_UNKNOWN,
))
def test_fallback_codes_require_message_or_safe_details(code: ErrorCode) -> None:
    for message, details in (("", None), ("  ", {})):
        with pytest.raises(ValueError, match="requires a nonempty message or safe_details"):
            AIError(code, message, safe_details=details)
    assert str(AIError(code, "Failed to read back the terminal receipt")) == "Failed to read back the terminal receipt"
    assert AIError(code, safe_details={"phase": "terminal_receipt_readback"}).safe_details == {
        "phase": "terminal_receipt_readback",
    }


def test_non_fallback_codes_allow_omitting_safe_details() -> None:
    for error in (AIError(ErrorCode.AUTHORIZATION_DENIED), AIError(ErrorCode.AUTHORIZATION_DENIED, safe_details=None)):
        assert error.safe_details == {}
        assert error.to_safe_error(operation_id="operation").safe_details == {}


@pytest.mark.parametrize("code", (
    ErrorCode.INTERNAL_ERROR, ErrorCode.STORAGE_COMMIT_UNKNOWN, ErrorCode.EXECUTION_START_UNKNOWN,
    ErrorCode.STORAGE_INTEGRITY_ERROR,
    ErrorCode.TOOL_EFFECT_UNKNOWN, ErrorCode.TASK_EFFECT_UNKNOWN,
))
def test_durable_errors_without_original_details_keep_their_code(code: ErrorCode) -> None:
    legacy = AIError.from_durable(code, phase="execution_error_readback")
    assert legacy.code is code
    assert legacy.safe_details == {"phase": "execution_error_readback"}
    populated = AIError.from_durable(
        code, phase="execution_error_readback", safe_details={"reason": "expected_receipt_missing"},
    )
    assert populated.safe_details == {"reason": "expected_receipt_missing"}


def test_invalid_restored_output_binding_identifies_the_failure_without_echoing_input() -> None:
    with pytest.raises(AIError) as raised:
        restore_output("private-mode-value", {})
    assert raised.value.code is ErrorCode.AGENT_BINDING_UNAVAILABLE
    assert public_error_context(raised.value.to_safe_error(operation_id="diagnostic-probe").safe_details) == {
        "phase": "agent_output_binding", "reason": "output_binding_shape_invalid",
    }


def test_structured_redaction_identifies_a_cyclic_value_without_exposing_it() -> None:
    value = {"sensitive": "not-for-the-wire"}
    value["cycle"] = value
    with pytest.raises(AIError) as raised:
        StructuredRedactor().redact(value, classification=RedactionClass.SENSITIVE)
    assert raised.value.code is ErrorCode.REDACTION_FAILED
    assert public_error_context(raised.value.to_safe_error(operation_id="diagnostic-probe").safe_details) == {
        "phase": "structured_redaction", "reason": "cyclic_sensitive_value",
    }


@pytest.mark.asyncio
async def test_workspace_close_failure_exposes_its_stage_but_not_exception_text() -> None:
    failure = RuntimeError("private workspace path or process output")

    async def close() -> None:
        raise failure

    with pytest.raises(AIError) as raised:
        await _close_workspace_backend(SimpleNamespace(close=close))
    assert raised.value.code is ErrorCode.SANDBOX_CLEANUP_FAILED
    assert raised.value.__cause__ is failure
    assert public_error_context(raised.value.to_safe_error(operation_id="diagnostic-probe").safe_details) == {
        "phase": "sandbox_cleanup", "reason": "workspace_close_failed",
    }


@pytest.mark.parametrize(
    ("factory", "phase"),
    [(create_sql_storage_context, "sql_storage_context"), (SqlObjectStore, "sql_object_store")],
)
def test_sql_storage_requires_an_async_engine(factory, phase: str) -> None:
    with pytest.raises(AIError) as raised:
        factory(object())
    assert raised.value.code is ErrorCode.RUNTIME_DEPENDENCY_NOT_READY
    assert public_error_context(raised.value.to_safe_error(operation_id="diagnostic-probe").safe_details) == {
        "phase": phase, "reason": "async_engine_required",
    }
