"""Contract for terminal custom task readback at every admission boundary."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.task._runner import TaskNodeRunError, TaskNodeRunResult
from linktools.ai.task.engine._runner import TaskNodeExecutor


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["inspect", "waiting_retry", "started"])
@pytest.mark.parametrize("terminal", [
    ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED, ExecutionStatus.CANCELLED,
])
async def test_terminal_custom_execution_never_reexecutes_handler(entry, terminal):
    execution_id = "execution"
    principal = object()
    node = SimpleNamespace(effect_policy="replay_safe")
    handler = SimpleNamespace(run=AsyncMock())
    admission_status = {
        "inspect": terminal,
        "waiting_retry": ExecutionStatus.WAITING_RETRY,
        "started": ExecutionStatus.STARTED,
    }[entry]
    result = SimpleNamespace(
        status=terminal, output={"result": "saved"},
        error_code=ErrorCode.TASK_NODE_FAILED.value,
        safe_error_details={"reason": "confirmed"},
    )
    runner = object.__new__(TaskNodeExecutor)
    runner._execution_reads = SimpleNamespace(
        inspect=AsyncMock(return_value=SimpleNamespace(status=admission_status, task_attempt=1)),
        result=AsyncMock(return_value=result),
    )
    runner._execution = SimpleNamespace(claim_task_attempt=AsyncMock(
        return_value=SimpleNamespace(status=terminal),
    ))
    expected = TaskNodeRunResult("a" * 64, execution_id)
    runner._complete_output = AsyncMock(return_value=expected)
    args = (node, handler, {}, {}, {})
    kwargs = dict(principal=principal, correlation={}, graph_id="graph", execution_id=execution_id)

    if terminal is ExecutionStatus.SUCCEEDED:
        assert await runner._run_custom_execution(*args, **kwargs) is expected
        runner._complete_output.assert_awaited_once_with(
            node, result.output, execution_id=execution_id, principal=principal, graph_id="graph",
        )
    else:
        with pytest.raises(TaskNodeRunError) as failure:
            await runner._run_custom_execution(*args, **kwargs)
        assert failure.value.code is ErrorCode.TASK_NODE_FAILED
        assert failure.value.execution_id == execution_id
        assert failure.value.terminal_status is terminal
        assert failure.value.safe_details["reason"] == "confirmed"
        runner._complete_output.assert_not_awaited()

    runner._execution_reads.inspect.assert_awaited_once_with(execution_id, principal=principal)
    runner._execution_reads.result.assert_awaited_once_with(execution_id, principal=principal)
    if entry == "inspect":
        runner._execution.claim_task_attempt.assert_not_awaited()
    else:
        runner._execution.claim_task_attempt.assert_awaited_once_with(execution_id, principal=principal)
    handler.run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["inspect", "waiting_retry", "started"])
async def test_terminal_custom_execution_unavailable_result_requires_recovery(entry):
    principal = object()
    admission_status = {
        "inspect": ExecutionStatus.SUCCEEDED,
        "waiting_retry": ExecutionStatus.WAITING_RETRY,
        "started": ExecutionStatus.STARTED,
    }[entry]
    runner = object.__new__(TaskNodeExecutor)
    runner._execution_reads = SimpleNamespace(
        inspect=AsyncMock(return_value=SimpleNamespace(status=admission_status, task_attempt=1)),
        result=AsyncMock(side_effect=AIError(ErrorCode.STORAGE_UNAVAILABLE)),
    )
    runner._execution = SimpleNamespace(claim_task_attempt=AsyncMock(
        return_value=SimpleNamespace(status=ExecutionStatus.SUCCEEDED),
    ))
    handler = SimpleNamespace(run=AsyncMock())
    runner._complete_output = AsyncMock()
    with pytest.raises(TaskNodeRunError) as failure:
        await runner._run_custom_execution(
            SimpleNamespace(effect_policy="replay_safe"), handler, {}, {}, {},
            principal=principal, correlation={}, graph_id="graph", execution_id="execution",
        )
    assert failure.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
    assert failure.value.execution_id == "execution"
    assert failure.value.safe_details["phase"] == "task_result_confirmation"
    handler.run.assert_not_awaited()
    runner._complete_output.assert_not_awaited()
