#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Matched two-turn measurement; counts are evidence, not API contracts."""

import asyncio
import json
import os
import re
from contextvars import ContextVar
from functools import wraps
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from linktools.ai.capability import AgentContext, TraceCapability
from linktools.ai.capability.steps import AtomicStepPersistence
from linktools.ai.persistence._runtime_commands import StateCommands
from linktools.ai.persistence._pending_commands import PendingTurnStateCommands
from linktools.ai.persistence._start_commands import StartStateCommands
from linktools.ai.persistence.commands import ToolStateCommands
from linktools.ai.persistence._retention import RuntimeRetentionController
from pydantic_ai_harness.step_persistence import StepPersistence
from sqlalchemy.ext.asyncio import create_async_engine
from linktools.ai.persistence import SqlStepStore
from linktools.ai.migrate import provision_database
from linktools.ai.core import CommitPolicy, ExecutionStatus
from linktools.ai.execution import ExecutionManager
from linktools.ai.runtime._runtime_terminal_outcome import _RuntimeTerminalOutcome
from linktools.ai.runtime._conversation_service import ConversationService
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.persistence import _sql
from linktools.ai.persistence import _sql_state_rows
from linktools.ai.persistence.runs import RuntimeAgentRunStore
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime import _local as local_module
from linktools.ai.storage import InMemoryCacheBackend, SqlObjectStore

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features


pytestmark = pytest.mark.skipif(not os.environ.get("TURN_IO_OUTPUT"), reason="Set TURN_IO_OUTPUT to run this measurement probe.")


def _bind_bytes(value: object) -> int:
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, dict):
        return sum(_bind_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_bind_bytes(item) for item in value)
    return 0


@pytest.mark.asyncio
@pytest.mark.parametrize("checkpointed", (True,))
@pytest.mark.parametrize("coordinated", (False,))
@pytest.mark.parametrize("terminal", (False,))
async def test_two_turn_storage_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpointed: bool,
    coordinated: bool, terminal: bool,
) -> None:
    root = Path(__file__).resolve().parents[2]
    assert Path(local_module.__file__).resolve().is_relative_to(root)
    assert Path(_sql.__file__).resolve().is_relative_to(root)
    payload = "x" * int(os.environ.get("TURN_IO_TOOL_BYTES", "0")) or "done"
    tool_effect_policy = os.environ.get("TURN_IO_TOOL_POLICY", "replay_safe")
    assert tool_effect_policy in {"none", "replay_safe"}
    counts: Counter[str] = Counter()
    active = False

    def count(key: str, amount: int = 1) -> None:
        if active:
            counts[key] += amount

    def traced(original, prefix, name):
        async def invoke(*args, **kwargs):
            count(f"{prefix}.{name}")
            result = await original(*args, **kwargs)
            if prefix == "cache":
                if name == "get" and result is not None:
                    count("cache.get_bytes", len(result))
                elif name == "put":
                    count("cache.put_bytes", len(args[2]))
                elif name == "append" and args[4] is not None:
                    count("cache.append_bytes", len(args[4]))
                elif name == "read_batch":
                    count("cache.batch_bytes", sum(len(item[2]) for item in result if item[2] is not None))
            return result
        return invoke

    for cls, prefix, names in (
        (_sql.SqlStateStore, "state", ("read", "mutate", "read_record", "read_records", "refresh_records")),
        (_sql.SqlStateStorageGroup, "group", ("read", "read_many", "get_records", "mutate")),
        (InMemoryCacheBackend, "cache", ("get", "put", "delete", "contains_many", "append", "read_batch", "ack")),
        (InMemoryCacheBackend, "coordination", ("claim_turn", "read_turn", "read_turn_by_request", "read_turn_by_session", "renew_turn", "release_turn", "cancel_turn")),
        (SqlObjectStore, "object", ("stat",)),
    ):
        for name in names:
            monkeypatch.setattr(cls, name, traced(getattr(cls, name), prefix, name))

    # Labels follow the real async owner, including its owned child tasks. Each
    # SQL statement retains its own path: nested owners can share a transaction.
    boundaries: ContextVar[tuple[str, ...]] = ContextVar("measurement_boundaries", default=())

    def owned(original, label):
        @wraps(original)
        async def invoke(*args, **kwargs):
            selected = label(*args, **kwargs) if callable(label) else label
            token = boundaries.set((*boundaries.get(), selected))
            try:
                return await original(*args, **kwargs)
            finally:
                boundaries.reset(token)
        return invoke

    for cls, prefix, names in (
        (StartStateCommands, "execution", (
            "read_session_start", "reserve_start_checkpoint", "commit_start_checkpoint",
            "commit_agent_attempt_checkpoint", "commit_prepared_agent_attempt_checkpoint",
            "commit_start_attempt_checkpoint", "commit_recovery_handoff",
        )),
        (StateCommands, "execution", (
            "commit_terminal_checkpoint", "commit_cancel_checkpoint",
        )),
        (PendingTurnStateCommands, "execution", ("commit_pending_turn",)),
        (ToolStateCommands, "execution", ("commit_tool_admission_boundary",
            "commit_tool_terminal_boundary", "commit_tool_admission", "commit_tool_terminal")),
        (ExecutionManager, "execution", ("load_result_authorized",)),
        (RuntimeRetentionController, "retention", ("release_execution_handoff", "release_session")),
        (_RuntimeTerminalOutcome, "runtime", ("commit_success",)),
        (local_module.LocalExecutionBackend, "runtime", (
            "release_runtime_execution", "_release_session_execution",
        )),
    ):
        for name in names:
            monkeypatch.setattr(cls, name, owned(getattr(cls, name), f"{prefix}.{name}"))

    monkeypatch.setattr(ConversationService, "load_session_context", classmethod(owned(
        ConversationService.load_session_context.__func__, "conversation.load_session_context",
    )))

    def native_boundary(self, **kwargs):
        kinds = [value.kind for value in (*self._atomic_pending_events, *kwargs.get("events", ()))]
        snapshot = kwargs.get("snapshot")
        return "native.commit[" + ",".join(kinds or ["no_events"]) + ";snapshot=" + (
            "none" if snapshot is None else snapshot.state
        ) + "]"

    monkeypatch.setattr(AtomicStepPersistence, "_atomic_commit",
                        owned(AtomicStepPersistence._atomic_commit, native_boundary))

    original_record = _sql_state_rows._record_from_row
    def record_from_row(row):
        result = original_record(row)
        count("state.source_records")
        count("state.source_record_json_bytes", len(json.dumps(dict(result.data), ensure_ascii=False, separators=(",", ":")).encode("utf-8")))
        return result
    monkeypatch.setattr(_sql_state_rows, "_record_from_row", record_from_row)

    original_put, original_open = SqlObjectStore.put, SqlObjectStore.open
    async def put(self, key, chunks, **kwargs):
        count("object.put")
        async def observed() -> AsyncIterator[bytes]:
            async for chunk in chunks:
                count("object.put_bytes", len(chunk))
                yield chunk
        return await original_put(self, key, observed(), **kwargs)
    async def open_object(self, key):
        count("object.open")
        async for chunk in original_open(self, key):
            count("object.open_bytes", len(chunk))
            yield chunk
    monkeypatch.setattr(SqlObjectStore, "put", put)
    monkeypatch.setattr(SqlObjectStore, "open", open_object)

    # The old tree has a three-second owner-observation cache. The fresh-source
    # comparison disables only that memo, preserving its pending-owner guard.
    if os.environ.get("TURN_IO_FRESH_BASELINE") == "1":
        original_require = RuntimeAgentRunStore.require_active_producer
        async def fresh(self, agent_run_id):
            self._producer_observed_until.clear()
            return await original_require(self, agent_run_id)
        monkeypatch.setattr(RuntimeAgentRunStore, "require_active_producer", fresh)

    transactions: list[dict[str, object]] = []
    open_transactions: dict[int, dict[str, object]] = {}
    transaction_rounds = []
    table_pattern = re.compile(r'\b(?:FROM|JOIN|INTO|UPDATE)\s+["`\[]?(ai_[A-Za-z0-9_]+)', re.IGNORECASE)

    def new_transaction(connection, *, began_in_window):
        transaction = {"id": len(transactions) + 1, "begin_boundary": list(boundaries.get()),
                       "began_in_window": began_in_window, "statements": [], "outcome": "open"}
        transactions.append(transaction)
        open_transactions[id(connection)] = transaction
        return transaction

    def sql(connection, cursor, statement, parameters, context, many):
        if not active:
            return
        word = statement.lstrip().split()[0].upper()
        count("sql." + word)
        count("sql.bind_text_blob_bytes", _bind_bytes(parameters))
        transaction = open_transactions.get(id(connection))
        if transaction is None:
            transaction = new_transaction(connection, began_in_window=False)
        transaction["statements"].append({
            "verb": word, "tables": sorted(set(table_pattern.findall(statement))),
            "access": "write" if word in {"INSERT", "UPDATE", "DELETE"} else "read" if word == "SELECT" else "control",
            "boundary": list(boundaries.get()), "bound_text_blob_bytes": _bind_bytes(parameters),
        })

    def begin(connection):
        if active:
            count("sql.transactions")
            new_transaction(connection, began_in_window=True)

    def finish(connection, outcome):
        transaction = open_transactions.pop(id(connection), None)
        if active:
            count("sql." + ("commits" if outcome == "commit" else "rollbacks"))
        if transaction is not None:
            transaction["outcome"] = outcome
            transaction["end_boundary"] = list(boundaries.get())
            transaction["access"] = "write" if any(
                item["access"] == "write" for item in transaction["statements"]
            ) else "read_only"
            if active and outcome == "commit" and transaction["access"] == "write":
                count("sql.write_commits")

    def commit(connection):
        finish(connection, "commit")

    def rollback(connection):
        finish(connection, "rollback")

    calls: Counter[str] = Counter()
    effects: list[str] = []
    model_history: dict[str, list[int]] = {}
    async def work(_context: AgentContext[None]) -> str:
        effects.append("done")
        return payload
    async def model(messages, info):
        question = next(part.content for message in reversed(messages) for part in message.parts
                        if isinstance(part, UserPromptPart) and isinstance(part.content, str) and "question-" in part.content)
        calls[question] += 1
        model_history.setdefault(question, []).append(sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts))
        if calls[question] <= 3:
            return ModelResponse(parts=[ToolCallPart("work", {}, tool_call_id=f"call-{question}-{calls[question]}")])
        return ModelResponse(parts=[TextPart("answer")])
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'rounds.db'}")
    await provision_database(engine)
    steps = SqlStepStore(engine, namespace="turn-io", tenant_id="default")
    await steps.initialize()
    features = RuntimeFeatures("turn-io", defaults={"execution": {"retain_history": True}}, execution_commit=CommitPolicy.terminal() if terminal else CommitPolicy.sync())
    if checkpointed:
        features.capability(StepPersistence(store=steps, capture_frontier=os.environ.get("TURN_IO_FRONTIER", "1") == "1"), scope="runtime")
    if os.environ.get("TURN_IO_TRACE") == "1":
        features.capability(TraceCapability(), scope="runtime")
    features.tool(work, effect_policy=tool_effect_policy)
    features.agent("default", model="default", allow_tools=("work",))
    cache = InMemoryCacheBackend(max_bytes=16 * 1024 * 1024)
    storage = PersistenceStorage.sql(engine, cache=cache, coordination=cache if coordinated else None)
    rows = []
    async def table_counts():
        async with engine.connect() as connection:
            tables = (await connection.execute(text("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'ai_%'"))).scalars().all()
            return {name: (await connection.execute(text(f'SELECT count(*) FROM "{name}"'))).scalar_one()
                    for name in tables}
    event.listen(Engine, "before_cursor_execute", sql)
    event.listen(Engine, "begin", begin)
    event.listen(Engine, "commit", commit)
    event.listen(Engine, "rollback", rollback)
    try:
        async with Persistence.open("turn-io", storage=storage) as persistence, Runtime.open(
            persistence=persistence, features=model_features(_Models(_UsageFunctionModel(model)), features),
        ) as runtime:
            session = await runtime.agents.get().create_session("session")
            inspect_tables = os.environ.get("TURN_IO_TABLE_ROWS") == "1"
            table_rows_before = await table_counts() if inspect_tables else {}
            backend = runtime._execution_service.runtime_backend()
            for turn in range(2):
                counts.clear()
                transactions = []
                open_transactions.clear()
                active = True
                execution = await session.start(f"question-{turn}", idempotency_key=f"round-{turn}")
                result = await execution.wait(timeout_seconds=15)
                assert result.result.status is ExecutionStatus.SUCCEEDED
                assert result.result.output == {"text": "answer"}
                # Include retained lifetime release and already-owned durable work,
                # not only the public result that can precede owner cleanup.
                worker = backend._tasks.get(execution.execution_id)
                if worker is not None:
                    await asyncio.wait_for(asyncio.shield(worker), 10)
                owner = backend.turn_lifecycle.owners.get(execution.execution_id)
                if owner is not None:
                    await asyncio.wait_for(owner.closed.wait(), 10)
                active = False
                assert sum(tx["outcome"] == "commit" for tx in transactions) == counts["sql.commits"]
                assert sum(tx["outcome"] == "rollback" for tx in transactions) == counts["sql.rollbacks"]
                assert sum(tx["outcome"] == "commit" and tx["access"] == "write" for tx in transactions) == counts["sql.write_commits"]
                rows.append(dict(counts))
                transaction_rounds.append({
                    "turn": turn, "transactions": transactions,
                    "unattributed_statements": sum(not item["boundary"] for tx in transactions for item in tx["statements"]),
                    "unattributed_transactions": sum(not any(item["boundary"] for item in tx["statements"]) for tx in transactions),
                    "unattributed_write_statements": sum(item["access"] == "write" and not item["boundary"]
                                                         for tx in transactions for item in tx["statements"]),
                    "open_transactions": len(open_transactions),
                })
            table_rows_after = await table_counts() if inspect_tables else {}
            assert calls == {"question-0": 4, "question-1": 4}
            assert len(effects) == 6
            assert model_history == {"question-0": [0, 1, 2, 3], "question-1": [3, 4, 5, 6]}
            replay = await session.start("question-1", idempotency_key="round-1")
            assert (await replay.wait(timeout_seconds=10)).result.output == {"text": "answer"}
            assert len(effects) == 6 and sum(calls.values()) == 8
            counts.clear()
            transactions = []
            open_transactions.clear()
            active = True
            page = await runtime.history.messages("session", principal=runtime.default_principal, limit=100)
            parts = [part for message in page.items for part in message.parts]
            assert [part.content for part in parts if isinstance(part, UserPromptPart)] == ["question-0", "question-1"]
            assert len([part for part in parts if isinstance(part, ToolCallPart)]) == 6
            assert len([part for part in parts if isinstance(part, ToolReturnPart)]) == 6
            assert [part.content for part in parts if isinstance(part, TextPart)] == ["answer", "answer"]
            assert page.next_cursor is None
            if os.environ.get("TURN_IO_TRACE") == "1":
                metadata = await execution.model_interactions(include_content=False, limit=100)
                bodies = await execution.model_interactions(include_content=True, limit=100)
                assert len(metadata.items) == len(bodies.items) == 4
            active = False
            history_counts = dict(counts)
    finally:
        active = False
        event.remove(Engine, "before_cursor_execute", sql)
        event.remove(Engine, "begin", begin)
        event.remove(Engine, "commit", commit)
        event.remove(Engine, "rollback", rollback)
        await steps.close()
        await engine.dispose()
    output = Path(os.environ.get("TURN_IO_OUTPUT", ".dev/turn-io-measurement.jsonl"))
    with output.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"label": os.environ.get("TURN_IO_LABEL", "current"), "tool_payload_bytes": len(payload), "checkpointed": checkpointed, "capture_frontier": os.environ.get("TURN_IO_FRONTIER", "1") == "1",
                                 "coordinated": coordinated, "terminal": terminal, "trace": os.environ.get("TURN_IO_TRACE") == "1", "history_counts": history_counts, "tool_effect_policy": tool_effect_policy, "rounds": rows,
                                 "transaction_attribution": transaction_rounds,
                                 "table_row_delta": {name: table_rows_after[name] - table_rows_before.get(name, 0) for name in table_rows_after},
                                 "assertions": {"tools": len(effects), "model_calls": sum(calls.values()),
                                                "history_messages": len(page.items), "history_tool_returns": 6,
                                                "outputs": ["answer", "answer"], "replay_no_duplicate_effects": True}}) + "\n")
