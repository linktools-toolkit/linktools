#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public-API reproduction of parallel tool results crossing a Trace flush."""
import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from linktools.ai.capability import AgentContext, ToolCallIdentity, TraceCapability
from linktools.ai.core import CommitPolicy, Principal, TaskStatus, canonical_sha256
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.storage import InMemoryCacheBackend
from linktools.ai.task import Task, TaskGraph, TaskNode
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

if TYPE_CHECKING:
    from linktools.ai.inputs import AgentTaskInputContext, UserPromptInput
    from linktools.ai.storage import WriteBufferEntry
    from pydantic_ai.capabilities import ValidatedToolArgs
    from pydantic_ai.messages import ModelMessage, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, StreamFunctionDef
    from pydantic_ai.tools import RunContext, ToolDefinition

class ModelBinding:
    provider = 'test'
    model_identity = 'test:parallel-trace-flush'
    contract = {'version': 3, 'provider': provider, 'model_identity': model_identity,
                'input_mime_types': [], 'settings': {}}

    def __init__(self, stream: "StreamFunctionDef") -> None:
        self.stream = stream

    def materialize(self) -> FunctionModel:
        return FunctionModel(stream_function=self.stream)


class LatencyBuffer(InMemoryCacheBackend):
    async def read_batch(self, scope: str, *, limit: int) -> "tuple[WriteBufferEntry, ...]":
        await asyncio.sleep(0.05)
        return await super().read_batch(scope, limit=limit)


class FlushBeforeTools(AbstractCapability):
    def __init__(self, first_ready: asyncio.Event, first_returned: asyncio.Event,
                 third_ready: asyncio.Event, second_started: asyncio.Event,
                 assert_visible: Callable[[ToolCallIdentity, int, str], Awaitable[None]],
                 before_flush: Callable[[str, ToolCallIdentity, TraceCapability[None]], Awaitable[None]]) -> None:
        self.first_ready, self.first_returned = first_ready, first_returned
        self.third_ready, self.second_started = third_ready, second_started
        self.assert_visible = assert_visible
        self.before_flush = before_flush

    async def before_tool_execute(
        self, ctx: "RunContext[AgentContext[None]]", *, call: "ToolCallPart",
        tool_def: "ToolDefinition", args: "ValidatedToolArgs",
    ) -> "ValidatedToolArgs":
        if tool_def.name != 'read_synthetic':
            return args
        if args['label'] == 'second':
            await asyncio.wait_for(self.first_returned.wait(), 10)
            await asyncio.sleep(0.03)
            self.second_started.set()
        elif args['label'] == 'third':
            await asyncio.wait_for(self.first_ready.wait(), 10)
        identity = ToolCallIdentity.from_context(ctx)
        trace = TraceCapability.for_context(ctx)
        await self.before_flush(args['label'], identity, trace)
        await trace.flush()
        await self.assert_visible(identity, ctx.run_step, canonical_sha256(call.args_as_dict()))
        if args['label'] == 'first':
            self.first_ready.set()
        if args['label'] == 'third':
            self.third_ready.set()
        return args


@pytest.mark.asyncio
@pytest.mark.parametrize('buffered', [False, True])
async def test_parallel_tools_remain_writable_while_another_tool_flushes(tmp_path: Path, buffered: bool) -> None:
    first_ready, first_returned, third_ready, second_started = [asyncio.Event() for _ in range(4)]
    calls = []
    sibling_ready, release_sibling = asyncio.Event(), asyncio.Event()
    sibling: ToolCallIdentity | None = None
    sibling_trace: TraceCapability[None] | None = None

    async def stream(messages: "list[ModelMessage]", info: "AgentInfo") -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        returned = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        is_sibling = any(isinstance(p, UserPromptPart) and p.content == 'Read the sibling page.'
                         for m in messages for p in m.parts)
        if not returned:
            if is_sibling:
                yield {0: DeltaToolCall(name='read_synthetic', json_args='{"label":"sibling"}',
                                        tool_call_id='call-first')}
                return
            yield {i: DeltaToolCall(name='read_synthetic', json_args=json.dumps({'label': label}),
                tool_call_id='call-' + label) for i, label in enumerate(('first', 'second', 'third'))}
        else:
            assert len(returned) == (1 if is_sibling else 3)
            yield 'Synthetic pages read.'

    async def read_synthetic(ctx: AgentContext[None], label: str) -> dict[str, str]:
        """Read an independent synthetic page without external effects."""
        if label == 'first':
            await asyncio.wait_for(third_ready.wait(), 10)
            first_returned.set()
        elif label == 'third':
            await asyncio.wait_for(second_started.wait(), 10)
        calls.append(label)
        return {'label': label, 'text': 'Synthetic page'}

    async def sibling_call_is_visible(identity: ToolCallIdentity) -> bool:
        page = await runtime.executions.history(
            identity.execution_id, principal=identity.principal, tool_call_id=identity.tool_call_id,
        )
        return any(row.item_kind == 'tool_call' for row in page.items)

    async def before_flush(
        label: str, identity: ToolCallIdentity, trace: TraceCapability[None],
    ) -> None:
        nonlocal sibling, sibling_trace
        if label == 'sibling':
            sibling, sibling_trace = identity, trace
            assert not await sibling_call_is_visible(identity)
            sibling_ready.set()
            await asyncio.wait_for(release_sibling.wait(), 15)
        elif buffered and label == 'first':
            await asyncio.wait_for(sibling_ready.wait(), 15)
            assert sibling is not None and sibling.execution_id != identity.execution_id
            assert sibling_trace is not trace

    async def assert_visible(identity: ToolCallIdentity, step_index: int, arguments_digest: str) -> None:
        assert identity.agent_run_seq is not None
        assert identity.model_request_seq is not None
        page = await runtime.executions.history(
            identity.execution_id, principal=identity.principal,
            agent_run_seq=identity.agent_run_seq, model_request_seq=identity.model_request_seq,
            step_index=step_index, tool_call_id=identity.tool_call_id, include_content=True,
        )
        matched = [
            row for row in page.items
            if row.execution_id == identity.execution_id and row.item_kind == 'tool_call'
            and row.tool_name == identity.tool_name and row.status in {None, 'STARTED'}
        ]
        assert len(matched) == 1
        assert canonical_sha256(matched[0].content) == arguments_digest
        if buffered and identity.tool_call_id == 'call-first' and identity != sibling:
            assert sibling is not None and sibling_trace is not None
            assert not await sibling_call_is_visible(sibling)
            # A saved handle keeps the original owner even in another native run.
            await sibling_trace.flush()
            assert await sibling_call_is_visible(sibling)
            release_sibling.set()

    features = RuntimeFeatures('parallel-trace-flush', defaults={"execution": {"retain_history": True}})
    features.model('offline', ModelBinding(stream))
    features.agent('worker', model='offline', allow_tools=('read_synthetic',))
    features.tool(read_synthetic, effect_policy='none')
    features = features.with_defaults({"execution": {**features.defaults.get("execution", {}), "checkpoints": True}})
    features.capability(TraceCapability(commit=CommitPolicy.batch(
        buffer=LatencyBuffer(max_bytes=2**22), batch_size=128, flush_interval=60)
        if buffered else CommitPolicy.sync()))
    features.capability(
        FlushBeforeTools(first_ready, first_returned, third_ready, second_started, assert_visible, before_flush),
        id='public-flush-hook',
    )
    async with Runtime.open('parallel-trace-flush', features=features,
            storage=PersistenceStorage.from_root(tmp_path / 'runtime')) as runtime:
        principal = Principal('analyst', runtime.tenant_id)

        async def build_input(context: "AgentTaskInputContext") -> "UserPromptInput":
            return context.prompt

        task = Task.from_agent('parallel.worker', runtime.agents.get('worker'), build_input=build_input)
        nodes = [TaskNode('worker', task=task, input=AgentTaskInput('Read three independent pages.'))]
        if buffered:
            nodes.append(TaskNode('sibling', task=task, input=AgentTaskInput('Read the sibling page.')))
        run = await (await runtime.tasks.create(task)).start(
            TaskGraph('parallel', tuple(nodes)), principal=principal, idempotency_key='once',
        )
        outcome = await run.wait(timeout_seconds=30)
        assert outcome.result.status is TaskStatus.SUCCEEDED, outcome.result
        expected = ['first', 'second', 'sibling', 'third'] if buffered else ['first', 'second', 'third']
        assert sorted(calls) == expected
