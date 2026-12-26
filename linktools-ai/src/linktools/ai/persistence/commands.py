#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""State command entry points."""

from typing import TYPE_CHECKING

from ..errors import AIError, ErrorCode
from .graph_turns import GraphDeferredWait

from ._execution_commands import ExecutionStateCommands
from ._runtime_commands import StateCommands, TerminalConversationWrite, TerminalTraceWrite
from ._tool_commands import ToolStateCommands
from ._start_commands import StartStateCommands

from ._execution_management import StoredExecutionManagementAdapter
from ._recovery_commands import RuntimeRecoveryCommands

if TYPE_CHECKING:
    from ..task import TaskLease
    from ._task_repository import TaskRepositoryImpl
    from .turns import SessionTurnKey, SqlSessionTurns


def graph_task_repository(repository: object) -> "TaskRepositoryImpl | None":
    """Select the native grouped Task adapter, not an arbitrary implementation."""
    from ._task_repository import TaskRepositoryImpl

    return repository if type(repository) is TaskRepositoryImpl else None


def graph_deferred_wait(
    turns: "SqlSessionTurns", key: "SessionTurnKey", generation: int, *,
    step_store: object, task_repository: object, task_lease: "TaskLease | None",
    step_conversation_id: str, checkpoint_id: str, max_bytes: int,
) -> GraphDeferredWait:
    """Bind the checkpoint to the native owners needed for settlement."""
    from ._step_store import SqlStepStore

    task = graph_task_repository(task_repository)
    if task is None or type(step_store) is not SqlStepStore:
        raise AIError(ErrorCode.STORAGE_ATOMIC_BATCH_UNSUPPORTED)
    return GraphDeferredWait(
        turns, key, generation, step_store, step_conversation_id,
        checkpoint_id, task, task_lease, max_bytes,
    )


__all__ = ['ExecutionStateCommands', 'RuntimeRecoveryCommands', 'StateCommands', 'StartStateCommands', 'TerminalConversationWrite', 'TerminalTraceWrite', 'ToolStateCommands', 'StoredExecutionManagementAdapter', 'graph_task_repository', 'graph_deferred_wait']
