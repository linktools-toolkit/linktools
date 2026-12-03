#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""History pages don't hydrate execution bodies they do not expose."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from linktools.ai.core import (
    ExecutionLineageKind,
    ExecutionStatus,
    HmacCursorSigner,
    Principal,
    TenantAuthorizationPolicy,
    agent_conversation_id,
    agent_run_id,
)
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.history import History
from linktools.ai.history._service import DefaultExecutionHistoryService
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence._archive import ContentArchive
from linktools.ai.persistence._step_contracts import AgentRunCheckpoint, AgentRunRecord, StepEvent
from linktools.ai.storage import StoredPayload

from .test_history_projection_conformance import _reader
from .test_session_timeline import _execution


@pytest.mark.asyncio
async def test_history_pages_skip_unrelated_execution_bodies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = PersistenceStorage.sqlite(tmp_path / "history.db")
    body = "unrelated execution body " * 20000
    async with Persistence.open("history", tenant_id="tenant", storage=storage) as state:
        executions = state.execution.executions
        for execution_id in ("execution", "child"):
            child = execution_id == "child"
            record = _execution(execution_id, status=ExecutionStatus.SUCCEEDED, prompt=body)
            assert record.result is not None
            result = replace(record.result, output=StoredPayload.inline_json(body))
            record = replace(
                record, session_id=None, root_execution_id="execution",
                parent_execution_id="execution" if child else None,
                lineage_kind=ExecutionLineageKind.SUBAGENT if child else ExecutionLineageKind.RUN,
                parent_invocation_id="invocation" if child else None,
                durable_trace=True, completed_at=None,
            ).finalize_terminal(result)
            await executions.create_execution(replace(
                record, status=ExecutionStatus.STARTED, completed_at=None, result=None,
            ))
            run = agent_run_id(namespace="history", tenant_id="tenant", execution_id=execution_id, agent_run_seq=1)
            conversation = agent_conversation_id(namespace="history", tenant_id="tenant", execution_id=execution_id)
            await state.run_store.register_agent_run(AgentRunRecord(
                run, agent_id="agent", metadata={"agent_run_seq": "1"}, agent_conversation_id=conversation,
            ), execution_id=execution_id)
            await state.run_store.append_event(StepEvent(
                run, "TOOL_CALL_STARTED", 1, timestamp=datetime.now(timezone.utc),
                tool_call_id=execution_id, tool_name="example", event_index=1, idempotency_key=execution_id,
            ), execution_id=execution_id)
            await state.run_store.save_checkpoint(AgentRunCheckpoint(
                run, 10, [ModelResponse(parts=[TextPart("one")]), ModelResponse(parts=[TextPart("two")])],
                transcript_message_count_before=0,
            ), execution_id=execution_id)
            await state.run_store.flush_execution_projection(run, execution_id=execution_id)
            await executions.compare_and_swap(
                execution_id, tenant_id="tenant", expected_revision=record.revision,
                next_record=replace(record, revision=record.revision + 1),
            )

    read_contents = ContentArchive.read_contents

    async def read_without_unrelated_body(self, ids, *, codec, **kwargs):
        values = await read_contents(self, ids, codec=codec, **kwargs)
        if codec == "execution-payload":
            assert all(b"unrelated execution body " not in value for value in values)
        return values

    monkeypatch.setattr(ContentArchive, "read_contents", read_without_unrelated_body)
    owner = Principal("owner", "tenant", "user")
    async with Persistence.open("history", tenant_id="tenant", storage=storage, read_only=True) as state:
        history = History(DefaultExecutionHistoryService(
            state.execution.executions, TenantAuthorizationPolicy("tenant"), _reader(state),
            cursor_signer=HmacCursorSigner("history", b"history-key"),
        ), tenant_id="tenant")
        first = await history.trace("execution", principal=owner, limit=1)
        assert first.next_cursor is not None
        second = await history.trace("execution", principal=owner, cursor=first.next_cursor, limit=1)
        assert {item.execution_id for item in (*first.items, *second.items)} == {"execution", "child"}

        first = await history.transcript("execution", principal=owner, include_content=True, limit=1)
        assert first.next_cursor is not None
        second = await history.transcript(
            "execution", principal=owner, include_content=True, cursor=first.next_cursor, limit=1,
        )
        assert [item.text for item in (*first.items, *second.items)] == ["one", "two"]
        with pytest.raises(AIError) as denied:
            await history.trace("execution", principal=Principal("owner", "foreign-tenant", "user"))
        assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED
