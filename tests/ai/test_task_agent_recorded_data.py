#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph-owned Agent executions persist confirmed tool data independently of node status."""

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.agent import AgentRecordRule
from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus, Principal, TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import AgentTaskInput, AgentTaskInputContext, CaptureInputRequest
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.spec import AgentRecordRef
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from ._runtime_test_helpers import _Models, _UsageFunctionModel, native_checkpoint


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_graph_owned_agent_retains_recorded_facts_without_changing_node_outcome(
    tmp_path: Path, failed: bool,
) -> None:
    saves: list[str] = []
    seen_dependencies: list[str | None] = []

    async def save(ctx: AgentContext[None]) -> str:
        saves.append(ctx.execution_id)
        return "artifact-1"

    async def respond(messages, _info):
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            if failed:
                raise AIError(ErrorCode.MODEL_UNAVAILABLE, retryable=False)
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart("save", {}, tool_call_id="save-one")])

    namespace = "graph-agent-record"
    location = tmp_path / "state.db"
    features = RuntimeFeatures(namespace)
    features.capability(native_checkpoint(), scope="runtime")
    features.model("default", _Models(_UsageFunctionModel(respond)))
    features.tool(save, effect_policy="non_replay_safe")
    features.record(AgentRecordRule(
        id="saved", schema={"type": "array", "items": {"type": "string"}}, initial=[],
        on_committed={"save": lambda _old, result: [result]},
    ))
    features.agent("default", allow_tools=("save",), allow_subagents=(),
                   record={"refs": AgentRecordRef("saved")})

    async def consume(_messages, _info):
        return ModelResponse(parts=[TextPart("accepted")])

    features.model("consumer", _Models(_UsageFunctionModel(consume)))
    features.agent("consumer", model="consumer", allow_tools=(), allow_subagents=())

    storage = PersistenceStorage.sqlite(location)
    async with (
        Persistence.open(namespace, storage=storage) as state,
        Runtime.open(persistence=state, features=features) as runtime,
        TaskEngine.open(persistence=state) as engine,
    ):
        task = Task.from_agent("worker", runtime.agents.get())
        principal = Principal("worker-probe", runtime.tenant_id)

        async def build(context: AgentTaskInputContext) -> str:
            dependency = context.dependency_states["worker"]
            seen_dependencies.append(dependency.execution_id)
            if dependency.status is TaskStatus.FAILED:
                with pytest.raises(AIError) as failure:
                    await context.result("worker")
                assert failure.value.code is ErrorCode.TASK_DEPENDENCY_FAILED
                source = await runtime.executions.inspect(dependency.execution_id, principal=context.principal)
                assert source.status is ExecutionStatus.FAILED
                record = await state.execution.executions.get(source.execution_id, tenant_id=context.principal.tenant_id)
                assert record.revision == source.revision
                return f"Accept {record.recorded_data['refs'][0]}."
            return "Accept successful output."

        consumer = Task.from_agent("consumer", runtime.agents.get("consumer"), build_input=build)
        definition = TaskGraph("graph-worker", (
            TaskNode("worker", task=task, input=AgentTaskInput("save the artifact"), failure_policy="isolate"),
            TaskNode("consumer", ("worker",), task=consumer, input=AgentTaskInput(), dependency_policy="all_terminal"),
        ))
        graph = await engine.with_definitions(task, consumer).start(
            definition, principal=principal, idempotency_key="worker-run",
        )
        await graph.wait(timeout_seconds=15)
        states = {node.node_id: node for node in (await graph.state()).node_states}
        node = states["worker"]
        assert states["consumer"].status is TaskStatus.SUCCEEDED
        assert seen_dependencies == [node.execution_id if failed else None]
        assert node.status is (TaskStatus.FAILED if failed else TaskStatus.SUCCEEDED)
        assert node.execution_id is not None and saves == [node.execution_id]
        if failed:
            with pytest.raises(AIError) as error:
                await graph.result("worker")
            assert error.value.code is ErrorCode.TASK_NODE_FAILED
            reference = await engine.inputs.capture_input(states["consumer"].execution_id,
                CaptureInputRequest(principal, "capture-failed-worker", "clean"))
            artifact = await engine.inputs.read_agent(reference, principal=principal)
            assert artifact.prompt == "Accept artifact-1."
            dependency, = artifact.task_input.dependencies
            assert dependency.state.execution_id == node.execution_id
            assert dependency.source_ref is dependency.body_digest is None
            forged = replace(dependency, state=replace(dependency.state, execution_id="another-attempt"))
            with pytest.raises(AIError) as rejected:
                await engine.inputs.create_task_input(
                    replace(artifact.task_input, dependencies=(forged,)), principal=principal,
                    source_capture=reference, idempotency_key="other-worker-attempt",
                )
            assert rejected.value.code is ErrorCode.INPUT_CAPTURE_UNAVAILABLE
        else:
            assert await graph.result("worker") == {"text": "done"}
        identity = node.execution_id

    async with Persistence.open(namespace, storage=storage) as reopened:
        record = await reopened.execution.executions.get(identity, tenant_id="default")
        assert record is not None
        assert record.status is (ExecutionStatus.FAILED if failed else ExecutionStatus.SUCCEEDED)
        assert record.recorded_data == {"refs": ["artifact-1"]}
        assert saves == [identity]
