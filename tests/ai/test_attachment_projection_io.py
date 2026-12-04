#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cold read of parent and child attachment facts with large unrelated outputs."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from linktools.ai.core import ExecutionStatus, Principal, StopReason, UsageMetrics
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.history import History
from linktools.ai.model import StoredUserInput
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence.contracts import ResultRecord
from linktools.ai.persistence._archive import ContentArchive
from linktools.ai.storage import StoredPayload

from .test_attachment_facts import _fact
from .test_subagent_history_projection import _record


@pytest.mark.asyncio
async def test_reopened_attachment_facts_do_not_load_terminal_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = PersistenceStorage.sqlite(tmp_path / "facts.sqlite")
    principal = Principal("principal", "tenant")
    now = datetime.now(timezone.utc)
    accepted = _fact(fact="accepted", attachment_id="a" * 64, digest="b" * 64, position=0)
    async with Persistence.open("attachment-projection", tenant_id="tenant", storage=config) as state:
        for execution_id in ("root", "child"):
            lineage = {} if execution_id == "root" else {
                "parent_execution_id": "root", "root_execution_id": "root", "parent_invocation_id": "delegate",
            }
            original = _record(execution_id, created_at=now, **lineage)
            facts = [accepted, {**accepted, "position": 1, "attachment_id": "c" * 64}] if execution_id == "root" else []
            user_input = StoredUserInput(
                "user-content-v1", StoredPayload.inline_json({"items": []}),
                {"version": 1, "prompt": {"kind": "items", "items": []}, "files": [], "attachments": facts},
            )
            result = ResultRecord(StoredPayload.inline_json(execution_id + "result " * 200_000),
                                  StopReason.END_TURN, UsageMetrics(), now)
            await state.execution.executions.create_execution(replace(
                original, status=ExecutionStatus.SUCCEEDED, agent_run_seq=0,
                stored_user_input=user_input, result=result,
            ))

    load_content = ContentArchive._load_content

    async def forbid_terminal_output(self, content):
        raw = await load_content(self, content)
        assert b"result " * 1000 not in raw, "attachment facts loaded unrelated terminal output"
        return raw

    monkeypatch.setattr(ContentArchive, "_load_content", forbid_terminal_output)
    async with Persistence.open("attachment-projection", tenant_id="tenant", storage=config, read_only=True) as state:
        async with History.open(persistence=state) as history:
            root = await history.attachment_facts("root", principal=principal)
            assert [f.attachment_id for f in root.items] == [accepted["attachment_id"], "c" * 64]
            assert all(f.execution_id == "root" for f in root.items)
            first = await history.attachment_facts("root", principal=principal, limit=1)
            assert first.next_cursor is not None
            tail = await history.attachment_facts("root", principal=principal, cursor=first.next_cursor)
            assert first.items + tail.items == root.items
            assert not (await history.attachment_facts("child", principal=principal)).items
            with pytest.raises(AIError) as crossed:
                await history.attachment_facts("child", principal=principal, cursor=first.next_cursor)
            assert crossed.value.code is ErrorCode.CURSOR_INVALID
            with pytest.raises(AIError) as denied:
                await history.attachment_facts("child", principal=Principal("principal", "denied"))
            assert denied.value.code is ErrorCode.AUTHORIZATION_DENIED
