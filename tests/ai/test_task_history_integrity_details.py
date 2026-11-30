"""Distinct durable integrity predicates have actionable diagnostics."""

from types import SimpleNamespace

import pytest

from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.history._history import _terminal_error_code
from linktools.ai.task import TaskNode
from linktools.ai.task.engine._runner import _parse_node


def test_invalid_persisted_task_node_identifies_missing_task_reference():
    node = TaskNode("unbound")
    with pytest.raises(AIError) as raised:
        _parse_node(node, request=False)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {
        "phase": "graph_parse_node", "reason": "task_reference_missing",
    }
    with pytest.raises(AIError) as raised:
        _parse_node(node, request=True)
    assert raised.value.code is ErrorCode.REQUEST_FIELD_INVALID
    assert raised.value.safe_details == {}


@pytest.mark.parametrize(
    ("status", "stored_code", "reason"),
    [
        (ExecutionStatus.FAILED, "private-invalid-code", "failed_execution_error_code_invalid"),
        (ExecutionStatus.CANCELLED, ErrorCode.INTERNAL_ERROR.value, "cancelled_execution_error_code_mismatch"),
    ],
)
def test_terminal_history_distinguishes_invalid_failure_and_cancellation(status, stored_code, reason):
    record = SimpleNamespace(status=status, error_code=stored_code)
    with pytest.raises(AIError) as raised:
        _terminal_error_code(record)
    assert raised.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
    assert raised.value.safe_details == {"phase": "history_terminal_error_code", "reason": reason}
