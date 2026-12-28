#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Session timeline recovery handoff regressions."""

from linktools.ai.runtime._runtime_pending_execution import _RuntimePendingExecution
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._turn_lifecycle import _RuntimeTurnLifecycle
from linktools.ai.runtime._terminal_checkpoint_publisher import _TerminalCheckpointPublisher
from linktools.ai.persistence import Persistence
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from linktools.ai.core import (
    ExecutionEventType,
    ExecutionStatus,
    IdempotencyStatus,
    ResourceKind,
    SessionStatus,
    StopReason,
    UsageMetrics,
)
from linktools.ai.execution import IdempotencyRecord
from linktools.ai.errors import ErrorCode
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.runtime._terminal_handoff import _TerminalHandoffCoordinator
from linktools.ai.persistence import PersistenceDomain, PersistenceStorage
from linktools.ai.persistence.contracts import (
    ConversationCursor,
    RecoveryConversationIntent,
    RecoveryTerminalHandoff,
    RecoveryTerminalOutcome,
    ExecutionRecoveryDetail,
    ExecutionRecoveryState,
    RecoveryHandoffPhase,
    SessionRecord,
)
from linktools.ai.persistence._step_contracts import (
    AgentRunCheckpoint,
    AgentRunRecord,
)
from linktools.ai.storage import StoredPayload
from linktools.ai.persistence._runtime_commands import StateCommands
from tests.ai.test_session_timeline import _execution


def _session() -> SessionRecord:
    now = datetime.now(timezone.utc)
    return SessionRecord(
        session_id="session",
        owner_principal_id="owner",
        status=SessionStatus.OPEN,
        revision=0,
        cwd=None,
        metadata={},
        created_at=now,
        updated_at=now,
        closed_at=None,
        active_execution_id=None,
        agent_id="agent",
    )


@pytest.mark.asyncio
async def test_terminal_handoff_does_not_redecode_validated_inline_output(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = StoredPayload.from_json(StoredPayload.inline_json({"answer": [1, 2]}).to_json())

    def unexpected_decode(_payload: StoredPayload) -> object:
        pytest.fail("handoff redecoded immutable inline content")

    monkeypatch.setattr(StoredPayload, "decode", unexpected_decode)
    coordinator = _TerminalHandoffCoordinator(SimpleNamespace())
    await coordinator._validate_handoff_output(payload, None)
    attached = StoredPayload("inline", "json-attachments", "a" * 64, 1, {
        "format": "test", "content": {"a": None}, "attachments": [{
            "path": ["a"], "ref": {"store_id": "test", "key": "value", "digest": "b" * 64, "size": 1},
        }],
    })
    with pytest.raises(ValueError, match="attachment payload requires ObjectStore resolution"):
        await coordinator._validate_handoff_output(attached, None)


@pytest.mark.asyncio
async def test_completed_handoff_reuses_validated_result_for_conversation_readback(monkeypatch: pytest.MonkeyPatch) -> None:
    async with Persistence.open("completed-handoff", tenant_id="tenant", storage=PersistenceStorage.in_memory()) as state:
        repository = state.execution.executions
        terminal = replace(_execution("execution", status=ExecutionStatus.FAILED, prompt="prompt",
                                       error_code=ErrorCode.EXECUTION_FAILED.value), conversation=True)
        result = terminal.result
        assert result is not None
        await state.conversation.sessions.create(_session())
        await repository.create_execution(terminal)
        identity = IdempotencyRecord(
            scope="scope", idempotency_key="once", request_digest="a" * 64,
            resource_kind=ResourceKind.EXECUTION, resource_id=terminal.execution_id,
            status=IdempotencyStatus.FAILED, result_digest=None, error_code=terminal.error_code,
            created_at=terminal.created_at, updated_at=terminal.updated_at,
        )
        await state.execution.idempotency.reserve(identity)
        handoff = RecoveryTerminalHandoff(
            RecoveryTerminalOutcome(
                terminal.status, terminal.error_code, terminal.safe_error_details, result.stop_reason,
                result.output, None, result.usage, ExecutionEventType.EXECUTION_FAILED, {}, result.created_at,
            ), None, None,
        )
        checkpoint = replace(terminal, recovery=ExecutionRecoveryDetail(
            handoff_phase=RecoveryHandoffPhase.COMPLETED, terminal_handoff=handoff,
        ))
        commands = StateCommands(
            repository, namespace="completed-handoff", events=state.execution.events,
            conversation=state.conversation.sessions, conversation_run_store=state.run_store.read_store(PersistenceDomain.CONVERSATION),
            background_tasks=set(),
        )
        read = AsyncMock(wraps=repository.get_result)
        verify = AsyncMock(wraps=commands.verify_conversation_turn)
        monkeypatch.setattr(repository, "get_result", read)
        monkeypatch.setattr(commands, "verify_conversation_turn", verify)
        coordinator = _TerminalHandoffCoordinator(SimpleNamespace(
            _execution=state.execution, _execution_trace_atomic=True, _tenant_id="tenant",
            load_execution=repository.get, _runtime_commands=commands,
        ))
        observed = await coordinator.reconcile(checkpoint)
        assert observed == terminal
        read.assert_awaited_once_with("execution", tenant_id="tenant")
        verify.assert_awaited_once_with(observed, result)


@pytest.mark.asyncio
async def test_recovery_handoff_commits_timeline_with_session_continuation() -> None:
    state = PersistenceStorage.in_memory()
    state = Persistence(state)
    await state.initialize(namespace="session-timeline-recovery", tenant_id="tenant")
    try:
        session = await state.conversation.sessions.create(_session())
        assert session.history_id is not None
        await state.conversation.sessions.admit_execution(
            "session",
            tenant_id="tenant",
            execution_id="execution",
            expected=None,
        )

        archive = state.run_store.read_store(PersistenceDomain.CONVERSATION)
        now = datetime.now(timezone.utc)
        run = AgentRunRecord(
            agent_run_id="run",
            agent_conversation_id="conversation",
            parent_agent_run_id=None,
            agent_id="agent",
            metadata={"history_id": session.history_id},
            started_at=now,
        )
        agent_run_checkpoint = AgentRunCheckpoint(
            agent_run_id="run",
            step_index=1,
            messages=[
                ModelRequest(parts=[UserPromptPart(content="prompt")]),
                ModelResponse(parts=[TextPart(content="answer")]),
            ],
            agent_conversation_id="conversation",
            parent_agent_run_id=None,
            agent_id="agent",
            timestamp=now,
            state="complete",
            transcript_message_count_before=0,
        )

        class Lifecycle:
            async def materialize_from_recovery(self, **kwargs: object) -> None:
                assert kwargs == {
                    "target": PersistenceDomain.CONVERSATION,
                    "agent_run_id": "run",
                }
                if await archive.latest_checkpoint(agent_run_id="run") is None:
                    await archive.materialize_checkpoint(run, agent_run_checkpoint)

        await archive.materialize_checkpoint(run, agent_run_checkpoint)

        backend = object.__new__(LocalExecutionBackend)
        backend.pending_execution_ops = _RuntimePendingExecution(backend)
        backend.terminal_outcomes = _RuntimeTerminalOutcome(backend)
        backend.turn_lifecycle = _RuntimeTurnLifecycle(backend)
        backend.terminal_checkpoints = _TerminalCheckpointPublisher(backend)
        backend.terminal_handoff = _TerminalHandoffCoordinator(backend)
        backend._tenant_id = "tenant"
        backend._conversation = state.conversation
        backend._conversation_durable = True
        backend._run_stores = {
            PersistenceDomain.CONVERSATION: archive,
            PersistenceDomain.EXECUTION: object(),
            PersistenceDomain.CHECKPOINT: object(),
        }
        backend._run_store = state.run_store
        backend._agent_run_lifecycle = Lifecycle()
        terminal = replace(
            _execution("execution", status=ExecutionStatus.SUCCEEDED, prompt="prompt"),
            conversation=True,
        )
        observed = replace(terminal, status=ExecutionStatus.FINALIZING, result=None, completed_at=None)

        async def load_execution(execution_id: str, *, tenant_id: str):
            assert execution_id == "execution" and tenant_id == "tenant"
            return observed

        async def get_result(execution_id: str, *, tenant_id: str):
            assert execution_id == "execution" and tenant_id == "tenant"
            return observed.result

        backend.load_execution = load_execution
        backend._execution = SimpleNamespace(
            executions=SimpleNamespace(get_result=get_result)
        )
        backend._runtime_commands = StateCommands(
            state.execution.executions,
            namespace="session-timeline-recovery",
            events=state.execution.events,
            conversation=state.conversation.sessions,
            conversation_run_store=archive,
            background_tasks=set(),
        )

        intent = RecoveryConversationIntent(
            "session",
            None,
            ConversationCursor("run", history_id=session.history_id),
        )
        handoff = RecoveryTerminalHandoff(
            RecoveryTerminalOutcome(
                terminal_status=ExecutionStatus.SUCCEEDED,
                error_code=None,
                safe_error_details={},
                stop_reason=StopReason.END_TURN,
                output=StoredPayload.inline_json({"text": "answer"}),
                object_source_domain=None,
                usage=UsageMetrics(),
                terminal_event_type=ExecutionEventType.EXECUTION_SUCCEEDED,
                terminal_event_payload={"agent_run_id": "run"},
                result_created_at=now,
            ),
            "run",
            intent,
        )
        recovery_checkpoint = replace(observed, recovery=ExecutionRecoveryDetail(
            agent_run_id="run", handoff_phase=RecoveryHandoffPhase.PREPARED, terminal_handoff=handoff,
        ))

        await backend.terminal_handoff._resolve_handoff_conversation(recovery_checkpoint, handoff)

        resolved = await state.conversation.sessions.get("session", tenant_id="tenant")
        assert resolved is not None
        assert resolved.continuation == ConversationCursor(
            "run",
            history_id=session.history_id,
            message_count=2,
        )
        commits = await state.conversation.sessions.list_timeline_commits(
            "session",
            tenant_id="tenant",
            start_turn_seq=1,
            end_turn_seq=2,
        )
        assert commits == ()
        assert resolved.active_execution_id == "execution"

        observed = terminal
        await backend.terminal_handoff._resolve_handoff_conversation(recovery_checkpoint, handoff)
        commits = await state.conversation.sessions.list_timeline_commits(
            "session",
            tenant_id="tenant",
            start_turn_seq=1,
            end_turn_seq=2,
        )
        assert len(commits) == 1
        assert commits[0].execution_id == "execution"
        assert commits[0].start_message_index == 0
        assert commits[0].end_message_index == 2
    finally:
        await state.close()
