#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph-owned Agent executions persist confirmed tool data independently of node status."""

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart

from linktools.ai.agent import AgentRecordRule
from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus, TaskStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.inputs import AgentTaskInput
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

    storage = PersistenceStorage.sqlite(location)
    async with (
        Persistence.open(namespace, storage=storage) as state,
        Runtime.open(persistence=state, features=features) as runtime,
        TaskEngine.open(persistence=state) as engine,
    ):
        task = Task.from_agent("worker", runtime.agents.get())
        definition = TaskGraph("graph-worker", (
            TaskNode("worker", task=task, input=AgentTaskInput("save the artifact")),
        ))
        graph = await engine.with_definitions(task).start(
            definition, principal=runtime.default_principal, idempotency_key="worker-run",
        )
        await graph.wait(timeout_seconds=15)
        node, = (await graph.state()).node_states
        assert node.status is (TaskStatus.FAILED if failed else TaskStatus.SUCCEEDED)
        assert node.execution_id is not None and saves == [node.execution_id]
        if failed:
            with pytest.raises(AIError) as error:
                await graph.result("worker")
            assert error.value.code is ErrorCode.TASK_NODE_FAILED
        else:
            assert await graph.result("worker") == {"text": "done"}
        identity = node.execution_id

    async with Persistence.open(namespace, storage=storage) as reopened:
        record = await reopened.execution.executions.get(identity, tenant_id="default")
        assert record is not None
        assert record.status is (ExecutionStatus.FAILED if failed else ExecutionStatus.SUCCEEDED)
        assert record.recorded_data == {"refs": ["artifact-1"]}
        assert saves == [identity]
