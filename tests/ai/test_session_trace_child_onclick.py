"""Cold Session Trace names only the exact, authorized child execution."""

import sqlite3
from contextlib import closing

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturn, ToolReturnPart
from sqlalchemy import event
from sqlalchemy.engine import Engine

from linktools.ai.capability import AgentContext, SessionCapability, TraceCapability
from linktools.ai.core import AuthorizationAction, TenantAuthorizationPolicy
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.web import create_app

from ._runtime_test_helpers import _Models, _UsageFunctionModel, configure_execution, _wait_for_committed


class HostAuthorization(TenantAuthorizationPolicy):
    async def authorize(self, principal, action, resource):
        await super().authorize(principal, action, resource)
        if action is AuthorizationAction.EXECUTION_READ and resource.id in self.denied:
            raise AIError(ErrorCode.AUTHORIZATION_DENIED)

    def __init__(self):
        super().__init__()
        self.denied = set()


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", [False, True])
async def test_click_resolves_authorized_child_via_existing_execution_list(tmp_path, typed):
    namespace = "session-trace-child"
    tool_name = "delegate_task__reader" if typed else "delegate_task"
    ordinary_name = "delegate_task__ordinary"
    real_call = "real-invocation"
    fake_call = "ordinary-invocation"
    observed = []

    async def ordinary(_context: AgentContext[None], execution_id: str) -> ToolReturn:
        return ToolReturn(
            {"status": "SUCCEEDED", "execution_id": execution_id, "child_execution_id": execution_id},
            metadata={"child_execution_id": execution_id, "linktools.ai.delegate_call":"true"},
        )

    async def child(_messages, _info):
        return ModelResponse(parts=[TextPart("Child fixture")])

    async def parent(messages, _info):
        results = {part.tool_call_id: part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart)}
        if real_call in results:
            observed.append(results[real_call]["execution_id"])
            return ModelResponse(parts=[ToolCallPart(ordinary_name, {"execution_id": observed[-1]}, fake_call)])
        if fake_call in results:
            assert results[fake_call]["execution_id"] == observed[-1]
            return ModelResponse(parts=[TextPart("Parent fixture")])
        return ModelResponse(parts=[ToolCallPart(tool_name, {"task": "Read sample", **({"record_id": "x"} if typed else {"id": "reader"})}, real_call)])

    def features():
        f = RuntimeFeatures(namespace)
        configure_execution(f, retain_history=True)
        f.capability(TraceCapability(), scope="runtime")
        f.capability(SessionCapability(checkpoints=True), scope="runtime")
        return f

    storage = PersistenceStorage.from_root(tmp_path / "state")
    auth = HostAuthorization()
    writer = features()
    writer.model("default", _Models(_UsageFunctionModel(parent)))
    writer.model("reader", _Models(_UsageFunctionModel(child)))
    writer.tool(ordinary, name=ordinary_name)
    writer.agent("default", allow_subagents=("reader",), allow_tools=(ordinary_name,), allow_skills=())
    writer.agent("reader", model="reader", allow_subagents=(), allow_tools=(), allow_skills=(), input_schema={
        "type": "object", "properties": {"record_id": {"type": "string"}}, "required": ["record_id"],
    } if typed else None)
    async with Persistence.open(namespace, storage=storage) as p, Runtime.open(
        persistence=p, features=writer, authorization=auth,
    ) as runtime:
        principal = runtime.default_principal
        turns = {}
        for session_name in ("demo", "other"):
            await runtime.sessions.create_turn_session(session_name, principal=principal)
            handle = await runtime.sessions.start_turn(session_name, "Ask child", principal=principal,
                                                       agent="default", idempotency_key="one")
            turns[session_name] = handle.key.turn_id
            assert (await handle.wait_final(timeout_seconds=12)).status.value == "SUCCEEDED"
            await _wait_for_committed(lambda: runtime.history.turn_trace(session_name, handle.key.turn_id, principal=principal),
                                      lambda trace: bool(trace.items))
    turn_id = turns["demo"]

    # Simulate independent idempotency retention on the disposable database
    # after all write-side actors are closed. The child execution rows remain.
    with closing(sqlite3.connect(tmp_path / "state" / "runtime.db")) as db, db:
        removed = db.execute(
            "DELETE FROM ai_execution_records WHERE kind='idempotency' AND instr(payload_json, 'execution.subagent') > 0"
        ).rowcount
        assert removed == 2

    async with Persistence.open(namespace, storage=storage) as p, Runtime.open(
        persistence=p, features=features(), authorization=auth,
    ) as runtime:
        child_id, other_child = observed
        assert child_id != other_child
        owner = await runtime.executions.inspect(child_id, principal=principal)
        assert (owner.parent_execution_id, owner.root_execution_id, owner.parent_invocation_id) == (
            turn_id, turn_id, real_call,
        )
        assert (await runtime.history.trace(child_id, principal=principal)).items
        sql = []

        def record(_connection, _cursor, statement, _parameters, _context, _executemany):
            if statement.lstrip().lower().startswith("select"):
                sql.append(" ".join(statement.lower().split()))

        event.listen(Engine, "before_cursor_execute", record)
        try:
            page = await runtime.history.turn_trace("demo", turn_id, principal=principal)
        finally:
            event.remove(Engine, "before_cursor_execute", record)
        owner_reads = [statement for statement in sql if "from ai_execution_records" in statement]
        print("TRACE SELECTS:", len(sql), "batched owner lookups:", len(owner_reads))
        assert len(owner_reads) <= 2
        assert all("record_owners.key_locator in" in statement for statement in owner_reads)
        real_events = [row.payload for row in page.items if row.payload.get("tool_call_id") == real_call]
        fake_events = [row.payload for row in page.items if row.payload.get("tool_call_id") == fake_call]
        assert len(real_events) == len(fake_events) == 2
        assert all("child_execution_id" not in row for row in real_events)
        assert all("child_execution_id" not in row for row in fake_events)
        assert [row["kind"] for row in real_events if row.get("delegate_call")] == ["TOOL_CALL"]
        assert all("delegate_call" not in row for row in fake_events)
        assert all("delegate_result" not in row for row in real_events)
        assert all(row.payload["scope"] == "root" for row in page.items)

        # Paging does not merge/reorder any child events.
        rows, cursor = [], None
        while True:
            piece = await runtime.history.turn_trace("demo", turn_id, principal=principal, limit=1, cursor=cursor)
            rows.extend(piece.items)
            cursor = piece.next_cursor
            if cursor is None:
                break
        assert tuple(rows) == page.items

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(runtime=runtime, local_workspace=True)),
            base_url="http://test", headers={"X-LinkTools-Console":"1"},
        ) as client:
            event.listen(Engine, "before_cursor_execute", record)
            before = len(sql)
            try:
                response = await client.get("/api/executions", params={"parent_execution_id": turn_id, "limit": 1})
            finally:
                event.remove(Engine, "before_cursor_execute", record)
            assert response.status_code == 200, response.text
            print("CLICK SELECTS:", len(sql)-before)
            [item] = response.json()["items"]
            assert (item["execution_id"],item["lineage_kind"],item["parent_execution_id"],
                    item["root_execution_id"],item["parent_invocation_id"]) == (
                        child_id, "SUBAGENT", turn_id, turn_id, real_call,
                    )
            assert item["parent_invocation_id"] != fake_call
            assert response.json()["next_cursor"] is None
            wrong = await client.get("/api/executions", params={"parent_execution_id": turns["other"]})
            [other] = wrong.json()["items"]
            assert other["parent_invocation_id"] == real_call and other["execution_id"] == other_child
            assert (await client.get("/api/executions", params={"parent_execution_id": "wrong-parent"})).json()["items"] == []
            assert (await client.get(f"/api/executions/{child_id}/trace")).status_code == 200
            auth.denied.add(child_id)
            denied = await client.get("/api/executions", params={"parent_execution_id": turn_id})
            assert denied.status_code == 200 and denied.json()["items"] == []


@pytest.mark.asyncio
async def test_click_parent_filter_survives_sparse_paging_and_scan_cap(tmp_path):
    from dataclasses import replace
    from .test_runtime_execution_query import _record

    namespace = "child-click-sparse-pages"
    parent = "exec-001"
    ids = tuple(f"exec-{1000+i}" for i in range(1001))
    storage = PersistenceStorage.from_root(tmp_path / "sparse")
    async with Persistence.open(namespace, storage=storage) as p:
        repo = p.execution.executions
        # Programmatic fixture inserts owned child execution records, without
        # starting 1001 model jobs. This exercises the actual parent index/query.
        values = tuple(repo._stored("execution", (identity,), replace(
            _record(identity, agent_id="reader", parent_execution_id=parent),
            parent_invocation_id=f"invocation-{sequence}",
        )) for sequence, identity in enumerate(ids))
        await repo.state_store.mutate(lambda transaction: transaction.insert_records(values))

    auth = HostAuthorization()
    features = RuntimeFeatures(namespace)
    configure_execution(features, retain_history=True)
    async with Persistence.open(namespace, storage=storage) as p, Runtime.open(
        persistence=p, features=features, authorization=auth,
    ) as runtime, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(runtime=runtime, local_workspace=True)),
        base_url="http://test", headers={"X-LinkTools-Console":"1"},
    ) as client:
        auth.denied.update(ids[:-1])
        req = {"parent_execution_id": parent, "limit": 2}
        first = await client.get("/api/executions", params=req)
        assert first.status_code == 200, first.text
        assert first.json()["items"] == [] and first.json()["next_cursor"]
        second = await client.get("/api/executions", params={**req,"cursor":first.json()["next_cursor"]})
        [target] = second.json()["items"]
        assert target["execution_id"] == ids[-1] and target["parent_invocation_id"] == "invocation-1000"
        assert second.json()["next_cursor"] is None

        visible = {0, 2, 5, 8, 12, 600, 1000}
        auth.denied = {identity for i,identity in enumerate(ids) if i not in visible}
        seen, cursors = [], set()
        cursor = None
        while True:
            page = (await client.get("/api/executions", params={**req,**({"cursor":cursor} if cursor else {})})).json()
            seen.extend((row["execution_id"],row["parent_invocation_id"]) for row in page["items"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
            assert cursor not in cursors
            cursors.add(cursor)
        assert seen == [(ids[i],f"invocation-{i}") for i in sorted(visible)], seen
        print("PAGED:", len(seen), "uniquely authorized from", len(ids), "with", len(cursors), "continuations")
