"""Replaying a persisted code must not run the new-error contract on old evidence."""
from types import SimpleNamespace

import pytest

from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import ErrorCode
from linktools.ai.execution._management import (
    execution_recovery_error,
    stable_idempotency_error,
    stable_operation_error,
)
from linktools.ai.task._handler import TaskEffectResolution
from linktools.ai.task._runner import TaskNodeRunError
from linktools.ai.task._service_impl import _stable_operation_error


@pytest.mark.parametrize("code", [ErrorCode.INTERNAL_ERROR, ErrorCode.STORAGE_COMMIT_UNKNOWN])
def test_durable_execution_and_graph_codes_replay_with_phase(code):
    cases = (
        (stable_idempotency_error(code.value, ErrorCode.EXECUTION_NOT_READY), "execution_idempotency_replay"),
        (stable_operation_error(code.value), "execution_operation_replay"),
        (_stable_operation_error(code.value), "graph_operation_replay"),
    )
    for error, phase in cases:
        assert error.code is code
        assert error.safe_details == {"phase": phase}


def test_execution_recovery_preserves_captured_detail():
    record = SimpleNamespace(
        status=ExecutionStatus.RECOVERY_REQUIRED,
        error_code=ErrorCode.STORAGE_COMMIT_UNKNOWN.value,
        error_diagnostics=None,
        safe_error_details={"reason": "commit_response_lost"},
    )
    assert execution_recovery_error(record).safe_details == record.safe_error_details
    record.safe_error_details = {}
    assert execution_recovery_error(record).safe_details == {"phase": "execution_recovery"}
    record.error_code = ErrorCode.STORAGE_RECOVERY_REQUIRED.value
    assert execution_recovery_error(record).safe_details == {}


def test_task_result_rehydrates_without_modifying_effect_record_contract():
    effect = TaskEffectResolution("failed", error_code=ErrorCode.INTERNAL_ERROR)
    assert effect.safe_details == {}
    error = TaskNodeRunError(
        effect.error_code, "task-execution",
        safe_details=effect.safe_details, terminal_status=ExecutionStatus.FAILED,
    )
    assert error.code is ErrorCode.INTERNAL_ERROR
    assert error.execution_id == "task-execution"
    assert error.terminal_status is ExecutionStatus.FAILED
    assert error.safe_details == {"phase": "graph_execution_result"}
