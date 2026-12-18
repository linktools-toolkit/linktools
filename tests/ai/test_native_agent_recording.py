#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native Agent recording reaches the parent model through a real delegation."""

import asyncio
import shutil
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

import pytest
import anyio
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturn, ToolReturnPart
from pydantic_ai.models.function import AgentInfo
from pydantic_ai_harness.step_persistence import StepPersistence
from sqlalchemy import event, literal, select
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.agent import AgentRecordRule
from linktools.ai.capability import AgentContext, AgentResultCapability, AgentResultContext
from linktools.ai.core import ExecutionStatus, JsonValue
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import CancelExecutionRequest
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.persistence.contracts import ExecutionCancelRequestCommit
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime._execution import DefaultExecutionService
from linktools.ai.spec import AgentRecordRef, CapabilityRef

from ._runtime_test_helpers import _Models, _UsageFunctionModel
from .test_execution_recorded_data import _configured


def _count_sql(counts: Counter[str], statement: str) -> None:
    verb = statement.split(maxsplit=1)[0].upper()
    # This fixture's CTE statements are reads; their first token is not SELECT.
    if verb == "WITH":
        verb = "SELECT"
    if verb in {"SELECT", "INSERT", "UPDATE", "DELETE"}:
        counts[verb] += 1
        if verb == "SELECT" and "WITH content_owners AS" in statement:
            counts["content_prefetch"] += 1


def test_recording_sql_counter_includes_cte_reads() -> None:
    owners = select(literal(1).label("id")).cte("content_owners")
    counts: Counter[str] = Counter()
    _count_sql(counts, str(select(owners.c.id)))
    assert counts == {"SELECT": 1, "content_prefetch": 1}


async def _run_recording(
    tmp_path: Path, scenario: str, *, effect_policy: Literal["none", "non_replay_safe"] = "none",
    wrapped_result: bool = False, inherited: bool = False,
    projection: Literal["on", "error", "disabled", "file", "missing"] | None = None,
    deny_result: pytest.MonkeyPatch | None = None,
    empty_database: Path | None = None,
) -> dict[str, Counter[str]]:
    namespace = "native-agent-recording"
    saved: list[str] = []
    save_execution_ids: set[str] = set()
    child_blocked = asyncio.Event()
    release = asyncio.Event()
    values_seen_before_terminal: list[JsonValue] = []
    feedback: list[tuple[str, JsonValue]] = []
    projected_results: list[AgentResultContext] = []

    class AuditResult(AgentResultCapability[None]):
        id = "audit-result"

        async def agent_result(self, result: AgentResultContext):
            projected_results.append(result)
            assert result.status.value == ("FAILED" if scenario == "failure" else "SUCCEEDED")
            assert result.tenant_id == "default"
            if projection in {"file", "missing"}:
                assert result.data is None
                matches = [path async for path in anyio.Path(tmp_path).glob(f"{result.execution_id}.*.txt")]
                if not matches:
                    return None
                return {"saved_names": sorted([await path.read_text() for path in matches])}
            if scenario == "filtered":
                assert result.data is None
                return None
            assert set(result.data) == ({"refs", "failure_count"} if scenario == "failure" else {"refs"})
            refs = result.data["refs"]
            assert isinstance(refs, list)
            refs.append("only-in-provided-copy")
            if projection == "error":
                raise RuntimeError("sensitive failure details must not reach the model")
            return {"saved_count": len(refs) - 1}

    phase: str | None = None
    sql: dict[str, Counter[str]] = {"tools": Counter(), "handoff": Counter()}

    def executed(_connection, _cursor, statement, _parameters, _context, _many):
        if phase is not None:
            _count_sql(sql[phase], statement)

    async def save(ctx: AgentContext[None], name: str) -> dict[str, str] | ToolReturn:
        save_execution_ids.add(ctx.execution_id)
        saved.append(name)
        if projection == "file":
            await anyio.Path(tmp_path / f"{ctx.execution_id}.{name}.txt").write_text(name)
        if wrapped_result and name == "bar":
            return ToolReturn(return_value={"ref": name}, content="preview", metadata={"host_only": "ignored"})
        return {"ref": name}

    def record_refs(current: JsonValue, result: JsonValue) -> JsonValue:
        assert isinstance(current, list) and isinstance(result, dict) and result.keys() == {"ref"}
        ref = result["ref"]
        return [*current, ("x" * 8_300 + ref) if scenario == "unavailable" else ref]

    def record_count(current: JsonValue, result: JsonValue) -> JsonValue:
        assert isinstance(current, int) and isinstance(result, dict) and result.keys() == {"ref"}
        return current + 1

    async def child(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal phase
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            assert {tool.name for tool in info.function_tools} == {"save"}
            phase = "tools"
            return ModelResponse(parts=[
                ToolCallPart("save", {"name": "foo"}, tool_call_id="save-foo"),
                ToolCallPart("save", {"name": "bar"}, tool_call_id="save-bar"),
            ])
        phase = None  # Do not count the test's own durable inspection.
        assert sorted(part.content["ref"] for part in returns) == ["bar", "foo"]
        child_id, = save_execution_ids
        running = await persistence.execution.executions.get(child_id, tenant_id="default")
        assert running is not None and running.status is ExecutionStatus.STARTED
        values_seen_before_terminal.append(None if running.recorded_data is None else dict(running.recorded_data))
        phase = "handoff"
        if scenario == "failure":
            raise AIError(ErrorCode.MODEL_UNAVAILABLE, retryable=False)
        if scenario == "cancelled":
            child_blocked.set()
            await release.wait()
            raise AssertionError("child must be cancelled")
        return ModelResponse(parts=[TextPart("Artifacts saved.")])

    async def parent(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal phase
        tools = {tool.name: tool for tool in info.function_tools}
        if inherited and "delegate_task" not in tools:
            return await child(messages, info)
        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if returns:
            phase = None
            receipt, = returns
            feedback.append((receipt.outcome, receipt.content))
            return ModelResponse(parts=[TextPart("Finished delegation.")])
        delegate = tools["delegate_task"]
        assert "Null (for data or for a field) means unavailable" in delegate.description
        args = {"task": "save two artifacts"}
        if inherited:
            assert "id" not in delegate.parameters_json_schema.get("required", ())
        else:
            args["id"] = "child"
        return ModelResponse(parts=[ToolCallPart(
            "delegate_task", args, tool_call_id="delegate-child",
        )])

    denied_requests = []

    if deny_result is not None:
        original_load = DefaultExecutionService.load_authorized

        async def deny_child_record(service, execution_id, principal, action, **kwargs):
            if execution_id in save_execution_ids:
                assert action.value == "execution.read"
                denied_requests.append(execution_id)
                raise AIError(ErrorCode.AUTHORIZATION_DENIED)
            return await original_load(service, execution_id, principal, action, **kwargs)

        deny_result.setattr(DefaultExecutionService, "load_authorized", deny_child_record)

    tmp_path.mkdir(exist_ok=True)
    database = tmp_path / "recording.db"
    if empty_database is not None:
        shutil.copyfile(empty_database, database)
    engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
    try:
        if empty_database is None:
            await provision_database(engine)
        event.listen(engine.sync_engine, "after_cursor_execute", executed)
        native = SqlStepStore(engine, namespace=namespace, tenant_id="default")
        features = RuntimeFeatures(namespace)
        features.capability(StepPersistence(store=native, capture_frontier=True), scope="runtime")
        features.model("parent", _Models(_UsageFunctionModel(parent)))
        features.model("child", _Models(_UsageFunctionModel(child)))
        features.tool(save, effect_policy=effect_policy)
        if projection is not None:
            features.capability(AuditResult(), scope="agent")
        features.record(AgentRecordRule(
            id="saved-refs",
            schema={"type": "array", "items": {"type": "string"}},
            initial=[],
            on_committed={"save": record_refs},
        ))
        features.record(AgentRecordRule(
            id="saved-count", schema={"type": "integer"}, initial=0, on_committed={"save": record_count},
        ))
        features.record(AgentRecordRule(
            id="unused-rule", schema={"type": "integer"}, initial=0, on_committed={},
        ))
        configured = {
            "unconfigured": {},
            "unmatched": {"unused": AgentRecordRef("unused-rule")},
            "single": {"refs": AgentRecordRef("saved-refs")},
            "filtered": {"refs": AgentRecordRef("saved-refs", return_on=("failed",))},
        }.get(scenario, {
            "refs": AgentRecordRef("saved-refs"),
            "failure_count": AgentRecordRef("saved-count", return_on=("failed",)),
        })
        features.agent(
            "default", model="parent", allow_tools=("save",) if inherited else (),
            allow_skills=(), allow_subagents=("child",), record=configured if inherited else {},
            allow_capabilities=(),
        )
        features.agent(
            "child", model="child", allow_tools=("save",), allow_skills=(), allow_subagents=(),
            record=configured, allow_capabilities=("audit-result",) if projection in {"on", "error", "file", "missing"} else (),
        )
        async with Persistence.open(namespace, storage=PersistenceStorage.sql(engine)) as persistence, Runtime.open(
            persistence=persistence, features=features,
        ) as runtime:
            execution = await runtime.agents.get().start("Delegate once.")
            try:
                if scenario == "cancelled":
                    await asyncio.wait_for(child_blocked.wait(), 10)
                    child_id, = save_execution_ids
                    await asyncio.wait_for(runtime.executions.cancel(
                        child_id, CancelExecutionRequest(runtime.default_principal, "cancel-recorded-child"),
                    ), 10)
                assert (await execution.wait(timeout_seconds=10)).result.status is ExecutionStatus.SUCCEEDED
            finally:
                release.set()
            child_view, = await runtime.executions.list_children(
                execution.execution_id, principal=runtime.default_principal,
            )
            assert sorted(saved) == ["bar", "foo"]
            (outcome, receipt), = feedback
            assert isinstance(receipt, dict) and receipt["execution_id"] == child_view.execution_id
            if scenario == "failure":
                assert outcome == "failed"
                assert isinstance(receipt["error"], str) and "execution_status" not in receipt
                assert receipt["status"] == "FAILED" and "output" not in receipt
                assert receipt["error_code"] == "MODEL_UNAVAILABLE"
            elif scenario == "cancelled":
                assert outcome == "failed"
                assert isinstance(receipt["error"], str) and "execution_status" not in receipt
                assert receipt["status"] == "CANCELLED" and "output" not in receipt
                assert receipt["error_code"] == "EXECUTION_CANCELLED"
            else:
                assert outcome == "success"
                assert receipt["status"] == "SUCCEEDED" and receipt["output"] == {"text": "Artifacts saved."}
            (recorded_while_running,) = values_seen_before_terminal
            if scenario in {"unconfigured", "unmatched"}:
                assert recorded_while_running is None
                if scenario == "unconfigured":
                    if projection == "file" and deny_result is not None:
                        assert receipt["data"] is None
                        assert denied_requests == [child_view.execution_id]
                    elif projection == "file":
                        assert receipt["data"] == {"saved_names": ["bar", "foo"]}
                    elif projection == "missing":
                        assert receipt["data"] is None
                    else:
                        assert "data" not in receipt
                else:
                    assert receipt["data"] == {"unused": 0}
                operations = await persistence.checkpoint.tools.list_by_execution(
                    child_view.execution_id, tenant_id="default",
                )
                assert len(operations) == (0 if effect_policy == "none" else 2)
            else:
                assert isinstance(recorded_while_running, dict)
                expected_refs = ["bar", "foo"]
                if scenario == "unavailable":
                    expected_refs = ["x" * 8_300 + ref for ref in expected_refs]
                assert sorted(recorded_while_running["refs"]) == expected_refs
                if scenario not in {"single", "filtered"}:
                    assert recorded_while_running["failure_count"] == 2
                if scenario == "filtered":
                    if projection == "on":
                        assert receipt["data"] is None
                    else:
                        assert "data" not in receipt
                elif scenario == "unavailable" or projection == "error":
                    assert receipt["data"] is None
                    assert "sensitive failure details" not in repr(receipt)
                elif projection == "on":
                    assert receipt["data"] == {"saved_count": 2}
                else:
                    data = receipt["data"]
                    assert isinstance(data, dict)
                    assert sorted(data["refs"]) == ["bar", "foo"]
                    if scenario == "failure":
                        assert data["failure_count"] == 2
                    else:
                        assert "failure_count" not in data
            if projection in {"on", "error", "file", "missing"} and deny_result is None:
                (projected_result,) = projected_results
                assert projected_result.execution_id == child_view.execution_id
                record = await persistence.execution.executions.get(child_view.execution_id, tenant_id="default")
                assert record is not None
                if scenario == "unconfigured":
                    assert record.recorded_data is None
                else:
                    assert record.recorded_data is not None
                    assert sorted(record.recorded_data["refs"]) == ["bar", "foo"]
            else:
                assert not projected_results
        return sql
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_failed_delegation_reports_data_durably_captured_before_termination(tmp_path: Path) -> None:
    await _run_recording(tmp_path, "failure")


@pytest.mark.asyncio
async def test_recording_uses_tool_return_value_without_content_or_metadata(tmp_path: Path) -> None:
    await _run_recording(tmp_path, "failure", wrapped_result=True)


@pytest.mark.asyncio
async def test_inherited_delegate_receives_recorded_fields_without_discovery(tmp_path: Path) -> None:
    await _run_recording(tmp_path, "failure", inherited=True)


@pytest.mark.asyncio
async def test_delegate_reports_unavailable_data_without_hiding_output(tmp_path: Path) -> None:
    await _run_recording(tmp_path, "unavailable")


@pytest.mark.asyncio
async def test_cancelled_child_reports_confirmed_recorded_data_to_live_parent(tmp_path: Path) -> None:
    await _run_recording(tmp_path, "cancelled")


@pytest.mark.asyncio
@pytest.mark.parametrize("effect_policy", ("none", "non_replay_safe"))
async def test_recording_sql_does_not_scale_with_slot_count(
    tmp_path: Path, record_property, effect_policy: Literal["none", "non_replay_safe"],
) -> None:
    empty_database = tmp_path / "empty.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{empty_database}")
    try:
        await provision_database(engine)
    finally:
        await engine.dispose()
    results = {
        name: await _run_recording(tmp_path / name, name, effect_policy=effect_policy, empty_database=empty_database)
        for name in ("unconfigured", "unmatched", "single", "success", "filtered")
    }
    record_property("recording_sql_statements", repr(results))
    assert all(counts for run in results.values() for counts in run.values())
    assert results["unconfigured"]["tools"] == results["unmatched"]["tools"]
    assert results["single"] == results["success"]
    # Recording reuses the confirmed in-memory owner in the tool phase.
    assert results["single"]["tools"]["SELECT"] == 0
    assert results["filtered"]["tools"] == results["single"]["tools"]
    assert results["filtered"]["handoff"] == results["unconfigured"]["handoff"]



@pytest.mark.asyncio
async def test_stale_recording_observation_does_not_overwrite_or_reopen_current_owner(tmp_path: Path) -> None:
    storage = PersistenceStorage.sqlite(tmp_path / "observed-recording.db")
    async with Persistence.open("observed-recording", storage=storage, tenant_id="tenant") as state:
        executions = state.execution.executions
        await executions.create_execution(_configured())
        first = await executions.get_observed("execution", tenant_id="tenant")
        assert first is not None

        async def record(ref: str):
            def update(data):
                return {"refs": [*data["refs"], ref] if data is not None else [ref],
                        "count": data["count"] + 1 if data is not None else 1}

            return await executions.state_store.mutate(lambda transaction: executions.update_recorded_data_in_transaction(
                transaction, "execution", tenant_id="tenant", producer_generation=1, update=update, observed=first,
            ))

        second = await record("first")
        assert second is not None and second.value.recorded_data == {"refs": ["first"], "count": 1}
        third = await record("next")
        assert third is not None and third.value.recorded_data == {"refs": ["first", "next"], "count": 2}

        await executions.request_cancel(ExecutionCancelRequestCommit(
            "execution", third.value.revision, third.value.event_seq, "cancel", third.value.updated_at,
        ))
        assert await record("too-late") is None
        current = await executions.get("execution", tenant_id="tenant")
        assert current is not None and current.status is ExecutionStatus.CANCELLING
        assert current.recorded_data == third.value.recorded_data


@pytest.fixture(scope="module")
def recording_baseline(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str], Awaitable[dict[str, Counter[str]]]]:
    results: dict[str, dict[str, Counter[str]]] = {}

    async def measure(scenario: str) -> dict[str, Counter[str]]:
        if scenario not in results:
            root = tmp_path_factory.mktemp("recording-baseline")
            results[scenario] = await _run_recording(root / "run", scenario)
        return results[scenario]

    return measure


@pytest.mark.asyncio
@pytest.mark.parametrize(("scenario", "projection"), (
    ("success", "on"), ("failure", "on"), ("success", "error"),
    ("success", "disabled"),
))
async def test_agent_result_only_projects_selected_authorized_recorded_data(tmp_path, scenario, projection, recording_baseline):
    expected = await recording_baseline(scenario)
    assert await _run_recording(tmp_path / "projected", scenario, projection=projection) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("projection", ("file", "missing"))
async def test_agent_result_assembles_data_from_local_store_without_legacy_record(tmp_path, projection, record_property, recording_baseline):
    baseline = await recording_baseline("unconfigured")
    projected = await _run_recording(tmp_path / "projected", "unconfigured", projection=projection)
    record_property("agent_result_sql", repr((baseline, projected)))
    assert projected["tools"] == baseline["tools"]
    assert projected["handoff"]["SELECT"] <= baseline["handoff"]["SELECT"] + 1
    assert {key: value for key, value in projected["handoff"].items() if key not in {"SELECT", "content_prefetch"}} == {
        key: value for key, value in baseline["handoff"].items() if key not in {"SELECT", "content_prefetch"}
    }


@pytest.mark.asyncio
async def test_agent_result_does_not_invoke_host_before_authorization(tmp_path, monkeypatch):
    await _run_recording(tmp_path / "denied", "unconfigured", projection="file", deny_result=monkeypatch)



def test_agent_result_resolves_only_exact_projector_revision():
    class Result(AgentResultCapability[None]):
        id = "test-result"

    features = RuntimeFeatures[None]()
    capability = Result()
    features.capability(capability, scope="agent", revision=2)
    source = features.borrow()
    assert source.agent_result_capabilities((CapabilityRef("capability", "test-result", 2),)) == (capability,)
    assert source.agent_result_capabilities((CapabilityRef("capability", "test-result", 1),)) is None
    # A frozen reference alone cannot identify a removed AgentResult capability.
    # Existing runs must drain before the host removes that registration entirely.
    empty = RuntimeFeatures[None]().borrow()
    assert empty.agent_result_capabilities((CapabilityRef("capability", "test-result", 2),)) == ()


@pytest.mark.asyncio
async def test_agent_result_projection_detaches_input_and_accepts_mapping_output() -> None:
    from types import MappingProxyType

    original = {"items": ["stored"]}
    payload = {"items": ["projected"]}

    class MutateAndSkip(AgentResultCapability[None]):
        async def agent_result(self, result: AgentResultContext):
            result.data["items"].append("discard this")
            return None

    class Project(AgentResultCapability[None]):
        async def agent_result(self, result: AgentResultContext):
            assert result.data == original
            return MappingProxyType(payload)

    context = AgentResultContext("child", "tenant", ExecutionStatus.FAILED, original)
    projected = await AgentResultCapability.project((MutateAndSkip(), Project()), context)
    payload["items"].append("later change")
    assert original == {"items": ["stored"]}
    assert projected == {"items": ["projected"]}
