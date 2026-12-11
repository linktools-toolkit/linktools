#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A native Step Graph publishes one retained conversation turn without Trace."""

from contextlib import AsyncExitStack
from pathlib import Path

import pytest
from pydantic_ai.messages import BinaryContent, ModelResponse, TextPart, UserPromptPart
from pydantic_ai_harness.step_persistence import StepPersistence

from linktools.ai.core import CommitPolicy, TaskStatus, TenantAuthorizationPolicy
from linktools.ai.history import History
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.runtime._local import LocalExecutionBackend
from linktools.ai.session import CreateSessionRequest
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine
from linktools.ai.workspace import Workspace

from ._runtime_test_helpers import configure_execution
from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features, workspace_features


@pytest.mark.asyncio
@pytest.mark.parametrize("attachment", ("none", "file", "binary", "mixed", "cwd", "foreign-transcript"))
async def test_graph_step_reopens_exact_session_result_without_trace(
    tmp_path: Path, attachment: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    seen: list[bytes] = []
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    package = workspace / "package"
    package.mkdir()
    root_rule, package_rule = workspace / "AGENTS.md", package / "AGENTS.md"
    remembered = workspace / "remembered"
    remembered_rule = remembered / "AGENTS.md"
    if attachment == "cwd":
        remembered.mkdir()
        (remembered / "source.txt").write_text("previous attachment", encoding="utf-8")
        remembered_rule.write_text("INITIAL REMEMBERED RULE", encoding="utf-8")
        root_rule.write_text("CAPTURED ROOT RULE", encoding="utf-8")
        package_rule.write_text("CAPTURED PACKAGE RULE", encoding="utf-8")
    file = workspace / "source.txt"
    file.write_bytes(b"workspace-file")
    second = workspace / "second.txt"
    second.write_bytes(b"second-file")
    files = {"file": ("source.txt",), "mixed": ("source.txt", "second.txt")}.get(attachment, ())
    binary, tail = b"binary-content", b"binary-tail"
    prompt: str | tuple[str | BinaryContent, ...] = "graph question"
    if attachment == "binary":
        prompt = ("graph question", BinaryContent(binary, media_type="application/octet-stream"))
    elif attachment == "mixed":
        prompt = (
            "graph question", BinaryContent(binary, media_type="application/octet-stream"),
            "following text", BinaryContent(tail, media_type="application/octet-stream"),
        )
    expected = {
        "none": [], "cwd": [], "foreign-transcript": [], "file": [b"workspace-file"], "binary": [binary],
        "mixed": [b"workspace-file", b"second-file", binary, tail],
    }[attachment]

    async def model(_messages, _info):
        nonlocal calls
        calls += 1
        if attachment == "cwd" and calls == 2:
            assert "CAPTURED REMEMBERED RULE" in (_info.instructions or "")
            assert "CAPTURED ROOT RULE" in (_info.instructions or "")
            assert "CAPTURED PACKAGE RULE" in (_info.instructions or "")
            assert "MUTATED RULE" not in (_info.instructions or "")
        seen.extend(
            item.data for message in _messages for part in message.parts
            if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
            for item in part.content if isinstance(item, BinaryContent)
        )
        return ModelResponse(parts=[TextPart("retained graph output")])

    namespace = "graph-step-no-trace"
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    class HostAuthorization(TenantAuthorizationPolicy):
        pass

    authorization = HostAuthorization()
    async with AsyncExitStack() as stack:
        state = await stack.enter_async_context(Persistence.open(namespace, storage=storage))
        native = await state.create_step_store()
        stack.push_async_callback(native.close)
        features = (workspace_features(namespace, workspace=Workspace.load(workspace))
                    if files or attachment == "cwd" else RuntimeFeatures(namespace))
        configure_execution(features, retain_history=True)
        features.capability(StepPersistence(store=native, capture_frontier=True), scope="runtime")
        features.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
        model_features(_Models(_UsageFunctionModel(model)), features)
        runtime = await stack.enter_async_context(Runtime.open(
            persistence=state, features=features, authorization=authorization,
        ))
        principal = runtime.default_principal
        created = await runtime.sessions.create(CreateSessionRequest(
            principal, "graph-session", "create-session", cwd="package" if attachment == "cwd" else None,
        ))
        if attachment == "cwd":
            prior = await runtime.sessions.start_turn(
                created.session_id, "learn from a file", agent="default", principal=principal,
                idempotency_key="learn-scope", files=("remembered/source.txt",),
            )
            await prior.wait_final(timeout_seconds=10)
            learned = await state.session_turns.get_session(created.session_id)
            assert "remembered" in learned["config_json"]["instruction_scopes"]
            remembered_rule.write_text("CAPTURED REMEMBERED RULE", encoding="utf-8")
            dispatch = LocalExecutionBackend._dispatch_attached_graph

            async def dispatch_from_capture(backend, request, execution, identity, turn, **kwargs):
                assert turn.cwd == "package"
                assert {doc.content.strip() for doc in turn.repository_instructions.documents} == {
                    "CAPTURED ROOT RULE", "CAPTURED PACKAGE RULE", "CAPTURED REMEMBERED RULE",
                }
                assert execution.repository_instructions is None and execution.input_context is None
                root_rule.write_text("MUTATED RULE", encoding="utf-8")
                package_rule.unlink()
                remembered_rule.unlink()
                runner = kwargs["runner"]
                restored = await backend._hydrate_attached_graph_recovery(
                    execution, turn.key, turn.generation, runner=runner,
                    principal=request.principal, authorization=authorization,
                )
                assert restored.cwd == "package" and restored.repository_instructions == turn.repository_instructions
                return await dispatch(backend, request, execution, identity, restored, **kwargs)

            monkeypatch.setattr(LocalExecutionBackend, "_dispatch_attached_graph", dispatch_from_capture)
        task = Task.from_agent("native.agent", runtime.agents.get())
        engine = await stack.enter_async_context(TaskEngine.open(
            task, persistence=state, context=runtime.context, authorization=authorization,
        ))
        if attachment == "none":
            missing = TaskGraph("missing-session-graph", (TaskNode(
                "agent", task=task, input=AgentTaskInput("not admitted", session_id="missing"),
            ),))
            refused = await engine.start(missing, principal=principal, idempotency_key="missing-session")
            failed = (await refused.wait(timeout_seconds=10)).result
            assert failed.node_states[0].error_code == "AUTHORIZATION_DENIED"
            assert state.conversation.sessions is None
            assert calls == 0
        if attachment == "foreign-transcript":
            turns = state.session_turns
            transcript_state, archive, _ = turns._transcript_write_binding
            foreign = SqlStepStore(native.storage_context, namespace="other-graph", tenant_id=principal.tenant_id)
            stack.push_async_callback(foreign.close)
            turns.bind_transcript_writer(transcript_state, archive, foreign)
        graph = TaskGraph("source-graph", (TaskNode(
            "agent", task=task, input=AgentTaskInput(prompt, files=files, session_id=created.session_id),
        ),))
        run = await engine.start(graph, principal=principal, idempotency_key="start-graph")
        completed = (await run.wait(timeout_seconds=10)).result
        if attachment == "foreign-transcript":
            assert completed.node_states[0].error_code == "STORAGE_OWNER_MISMATCH"
            assert calls == 0
            return
        assert completed.status is TaskStatus.SUCCEEDED
        execution_id = (await run.execution("agent")).execution_id
        session = await runtime.sessions.get(created.session_id, principal=principal)
        items = (await session.timeline())["items"]
        expected_turns = [prior.key.turn_id, execution_id] if attachment == "cwd" else [execution_id]
        assert [item["turn_id"] for item in items] == expected_turns
        assert items[-1]["conversation_committed"] and items[-1]["output"] == {"text": "retained graph output"}
        if attachment == "cwd":
            session_row = await state.session_turns.get_session(created.session_id)
            assert set(session_row["config_json"]["instruction_scopes"]) == {".", "package", "remembered"}
        execution = await state.execution.executions.get(execution_id, tenant_id=principal.tenant_id)
        assert execution is not None and execution.requires_task_invocation_capture
        assert execution.restart_checkpoints and not execution.durable_trace and execution.session_id is None
        assert state.conversation.sessions is None

    file.unlink()
    second.unlink()
    async with (
        Persistence.open(namespace, storage=storage) as reopened,
        History.open(persistence=reopened, authorization=authorization) as history,
    ):
        turn = await history.turn_result(created.session_id, execution_id, principal=principal)
        assert turn["conversation_committed"] and turn["output"] == {"text": "retained graph output"}
        projected = turn["user_input"]["attachments"]
        assert sorted(item["size"] for item in projected) == sorted(map(len, expected))
        assert all(set(item) == {"attachment_id", "source", "media_type", "size", "position"} for item in projected)
    assert calls == (2 if attachment == "cwd" else 1)
    assert seen == ([b"previous attachment"] if attachment == "cwd" else expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ("unconfigured", "prepared", "prepared-with-file", "rejected"))
async def test_attached_graph_agent_call_owns_only_fresh_admitted_input(tmp_path, monkeypatch, outcome):
    from contextlib import asynccontextmanager
    from contextvars import ContextVar

    from sqlalchemy import event

    from linktools.ai.capability import AgentCallCapability
    from linktools.ai.errors import AIError, ErrorCode
    from linktools.ai.inputs import InputCaptures
    from linktools.ai.persistence._task_repository import TaskRepositoryImpl

    namespace = "graph-agent-call"
    with_file = outcome == "prepared-with-file"
    source_file = tmp_path / "source.txt"
    if with_file:
        source_file.write_bytes(b"original frozen file")
    storage = PersistenceStorage.from_root(tmp_path, exclusive_writer=True)
    class Authorization(TenantAuthorizationPolicy):
        pass

    authorization = Authorization()
    projected, sent, preflights, hydrated = [], [], [], []
    start = LocalExecutionBackend._start_attached_graph
    original_start = None

    def prepare(principal, agent_id, prompt):
        projected.append((principal, agent_id, prompt))
        if outcome == "rejected":
            raise AIError(ErrorCode.REQUEST_FIELD_INVALID, safe_details={"field": "prompt"})
        if with_file:
            assert prompt == "original Graph prompt"
            source_file.unlink()  # Any second read would now fail.
        return "adapted Graph prompt"

    async def model(messages, _info):
        sent.extend(part.content for message in messages for part in message.parts if isinstance(part, UserPromptPart))
        return ModelResponse(parts=[TextPart("done")])

    check_lease = TaskRepositoryImpl._require_unbound_task_lease

    async def count_preflight(repository, lease):
        preflights.append(lease.node_id)
        return await check_lease(repository, lease)

    monkeypatch.setattr(TaskRepositoryImpl, "_require_unbound_task_lease", count_preflight)
    async def remember_start(backend, request, reservation, **kwargs):
        nonlocal original_start
        original_start = (backend, request, reservation, kwargs)
        return await start(backend, request, reservation, **kwargs)

    monkeypatch.setattr(LocalExecutionBackend, "_start_attached_graph", remember_start)
    dispatch = LocalExecutionBackend._dispatch_attached_graph

    async def cold_read_before_dispatch(backend, request, execution, identity, turn, **kwargs):
        if outcome == "prepared":
            # Admission committed but the selected producer has not claimed its generation.
            old_backend, old_request, old_reservation, old_kwargs = original_start
            with pytest.raises(AIError) as replay:
                await start(old_backend, old_request, old_reservation, **old_kwargs)
            assert replay.value.code is ErrorCode.STORAGE_RECOVERY_REQUIRED
            assert len(projected) == 1
        runner = kwargs["runner"]
        reloaded = await backend._hydrate_attached_graph_recovery(
            execution, turn.key, turn.generation, runner=runner, principal=request.principal,
            authorization=authorization,
        )
        assert reloaded.prompt == turn.prompt
        hydrated.append(reloaded.model_prompt or reloaded.prompt)
        return await dispatch(backend, request, execution, identity, reloaded, **kwargs)

    monkeypatch.setattr(LocalExecutionBackend, "_dispatch_attached_graph", cold_read_before_dispatch)

    @asynccontextmanager
    async def components():
        async with AsyncExitStack() as stack:
            state = await stack.enter_async_context(Persistence.open(namespace, storage=storage))
            native = await state.create_step_store()
            stack.push_async_callback(native.close)
            features = (workspace_features(namespace, workspace=Workspace.load(tmp_path))
                        if with_file else RuntimeFeatures(namespace))
            configure_execution(features, retain_history=True)
            features.capability(StepPersistence(store=native, capture_frontier=True), scope="runtime")
            if outcome != "unconfigured":
                features.capability(AgentCallCapability(prepare), id="prepare-input", scope="agent")
            features.agent("default", model="default", allow_tools=(), allow_skills=(), allow_subagents=())
            model_features(_Models(_UsageFunctionModel(model)), features)
            runtime = await stack.enter_async_context(Runtime.open(
                persistence=state, features=features, authorization=authorization,
            ))
            task = Task.from_agent("native.agent", runtime.agents.get())
            engine = await stack.enter_async_context(TaskEngine.open(
                task, persistence=state, context=runtime.context, authorization=authorization,
            ))
            yield state, runtime, task, engine

    async with components() as (state, runtime, task, engine):
        principal = runtime.default_principal
        session = await runtime.sessions.create(CreateSessionRequest(principal, "graph-session", "create"))
        graph = TaskGraph("source-graph", (TaskNode(
            "node", task=task, input=AgentTaskInput("original Graph prompt", files=("source.txt",) if with_file else (),
                                                 session_id=session.session_id),
        ),))
        # Instrument only SELECTs attributable to the opt-in preflight, rather than unrelated Graph polls.
        from linktools.ai.persistence.commands import StateCommands
        preflight = StateCommands._prepare_fresh_canonical_graph_start
        sql = []
        # The shielded SQLite work inherits this marker; independent Graph polls do not.
        count_preflight_sql = ContextVar("count_preflight_sql", default=False)
        sync_engine = state.execution.executions.state_store.storage_group.context.engine.sync_engine

        async def count_sql(commands, *args, **kwargs):
            token = count_preflight_sql.set(True)

            def executed(_conn, _cursor, stmt, _parameters, _context, _many):
                if count_preflight_sql.get() and stmt.lstrip().upper().startswith("SELECT"):
                    sql.append(stmt)
            event.listen(sync_engine, "after_cursor_execute", executed)
            try:
                return await preflight(commands, *args, **kwargs)
            finally:
                event.remove(sync_engine, "after_cursor_execute", executed)
                count_preflight_sql.reset(token)

        monkeypatch.setattr(StateCommands, "_prepare_fresh_canonical_graph_start", count_sql)
        run = await engine.start(graph, principal=principal, idempotency_key="once")
        finished = (await run.wait(timeout_seconds=15)).result
        if outcome == "rejected":
            assert finished.node_states[0].error_code == ErrorCode.REQUEST_FIELD_INVALID.value
            assert (await (await runtime.sessions.get(session.session_id, principal=principal)).timeline())["items"] == []
            assert sent == [] and hydrated == []
            assert len(projected) == 1 and preflights == ["node"]
            return
        assert finished.status is TaskStatus.SUCCEEDED, finished
        execution_id = (await run.execution("node")).execution_id
        captures = InputCaptures.from_persistence(state, authorization=authorization, execution=runtime.executions)
        graph_id, frozen = await captures.read_invocation_node(execution_id, principal=principal)
        assert graph_id == graph.graph_id
        original = AgentTaskInput.from_mapping(frozen.input)
        if with_file:
            assert original.stored_prompt.view["prompt"] == {"kind": "text", "text": "original Graph prompt"}
            assert [item["path"] for item in original.stored_prompt.view["files"]] == ["source.txt"]
        else:
            assert original.prompt == "original Graph prompt"

    async with components() as (_state, _runtime, _task, engine):
        replay = await engine.start(graph, principal=principal, idempotency_key="once")
        assert (await replay.wait(timeout_seconds=15)).result.status is TaskStatus.SUCCEEDED
        assert (await replay.execution("node")).execution_id == execution_id

    if with_file:
        for content in (sent[0], hydrated[0]):
            assert content[-1] == "adapted Graph prompt"
            assert [item.data for item in content if isinstance(item, BinaryContent)] == [b"original frozen file"]
    else:
        assert sent == hydrated == ["original Graph prompt" if outcome == "unconfigured" else "adapted Graph prompt"]
    assert projected == ([] if outcome == "unconfigured" else [(principal, "default", "original Graph prompt")])
    assert preflights == ([] if outcome == "unconfigured" else ["node"])
    if outcome == "unconfigured":
        assert not sql
    else:
        assert len(sql) == (3 if with_file else 4), sql  # 3 fresh, 1 more for an exact observed replay.
