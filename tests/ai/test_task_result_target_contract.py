"""Verify terminal result target validation before persistence mutation."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.task import TaskLease


@pytest.mark.asyncio
@pytest.mark.parametrize("operation,reason", [("complete", "completion"), ("fail", "failed")])
@pytest.mark.parametrize("target", ["graph", "node", "missing"])
async def test_terminal_result_rejects_mismatched_or_missing_target(operation, reason, target):
    async with Persistence.open("terminal-target", storage=PersistenceStorage.in_memory(), tenant_id="tenant") as state:
        repository = state.task.tasks
        repository._mutate_with_event_retry = AsyncMock()
        lease = TaskLease("graph", "node", "tenant", "owner", 1, datetime.now(timezone.utc))
        kwargs = {"tenant_id": "tenant", "execution_id": "execution"}
        if operation == "complete":
            kwargs["result_digest"] = "a" * 64
        else:
            kwargs.update(error_code=ErrorCode.TASK_NODE_FAILED.value, error_digest="b" * 64)
        if target == "missing":
            lease = None
        else:
            kwargs[target + "_id"] = "different"

        with pytest.raises(AIError) as failure:
            await getattr(repository, operation)(lease, **kwargs)
        if target == "missing":
            assert failure.value.code is ErrorCode.REQUEST_FIELD_INVALID
        else:
            assert failure.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
            assert failure.value.safe_details["reason"] == f"{reason}_{target}_differs_from_lease"
        repository._mutate_with_event_retry.assert_not_awaited()
