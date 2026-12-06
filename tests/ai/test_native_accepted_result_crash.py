#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A TaskGraph's accepted output survives the gap before Execution settlement."""

import asyncio
import multiprocessing
import os
from pathlib import Path
from multiprocessing.connection import Connection

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.step_persistence import StepPersistence
from sqlalchemy.ext.asyncio import create_async_engine

from linktools.ai.capability import TraceCapability
from linktools.ai.core import ExecutionStatus, UsageMetrics
from linktools.ai.inputs import AgentTaskInput
from linktools.ai.migrate import provision_database
from linktools.ai.persistence import Persistence, PersistenceStorage, SqlStepStore
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.ai.task import Task, TaskGraph, TaskNode
from linktools.ai.task.engine import TaskEngine

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features


def _stop_before_execution_settlement(database: Path, ready: Connection) -> None:
    async def run() -> None:
        engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
        native = SqlStepStore(engine, namespace="native-result-crash", tenant_id="default")
        await provision_database(engine)
        features = RuntimeFeatures("native-result-crash")
        features.capability(StepPersistence(store=native, capture_frontier=True), scope="runtime")
        features.capability(TraceCapability(), scope="runtime")
        features.agent("default", model="default", allow_tools=())

        async def model(_messages, _info):
            return ModelResponse(parts=[TextPart("confirmed")], usage=RequestUsage(
                input_tokens=17, output_tokens=21, cache_read_tokens=8, cache_write_tokens=3,
            ))

        async with Persistence.open("native-result-crash", storage=PersistenceStorage.sql(engine)) as persistence:
            async with Runtime.open(persistence=persistence, features=model_features(
                _Models(_UsageFunctionModel(model)), features,
            )) as runtime:
                backend = runtime._execution_service.runtime_backend()

                async def exit_before_commit(current, *args, **kwargs):
                    ready.send(current.execution_id)
                    os._exit(17)

                backend._commit_success = exit_before_commit
                task = Task.from_agent("answer", runtime.agents.get())
                async with TaskEngine.open(task, persistence=persistence) as tasks:
                    graph = await tasks.start(TaskGraph("native", (
                        TaskNode("answer", task=task, input=AgentTaskInput("question")),
                    )), idempotency_key="once")
                    await graph.wait(timeout_seconds=10)

    asyncio.run(run())


@pytest.mark.asyncio
async def test_read_exact_result_after_process_exits_before_execution_commit(tmp_path: Path) -> None:
    database = tmp_path / "native-result.sqlite"
    ctx = multiprocessing.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_stop_before_execution_settlement, args=(database, send))
    process.start()
    send.close()
    try:
        await asyncio.to_thread(process.join, 20)
        assert process.exitcode == 17
        execution_id = receive.recv()
    finally:
        receive.close()
        if process.is_alive():
            process.kill()
            await asyncio.to_thread(process.join)
        process.close()

    engine = create_async_engine(f"sqlite+aiosqlite:///{database}")
    native = SqlStepStore(engine, namespace="native-result-crash", tenant_id="default")
    try:
        async with Persistence.open("native-result-crash", storage=PersistenceStorage.sql(engine)) as persistence:
            started = await persistence.execution.executions.get(execution_id, tenant_id="default")
            assert started is not None and started.status is ExecutionStatus.STARTED
        run, = await native.list_runs()
        terminal = await native.read_native_terminal(run_id=run.run_id)
        assert terminal is not None and terminal.outcome == "succeeded"
        accepted = terminal.accepted_result
        assert accepted is not None and accepted.output == {"text": "confirmed"}
        assert accepted.usage == UsageMetrics(
            model_requests=1, input_tokens=17, output_tokens=21, cache_read_tokens=8, cache_write_tokens=3,
        )
        snapshot = await native.latest_snapshot(run_id=run.run_id, include_interrupted=True)
        assert snapshot is not None and snapshot.state == "complete"
    finally:
        await native.close()
        await engine.dispose()
