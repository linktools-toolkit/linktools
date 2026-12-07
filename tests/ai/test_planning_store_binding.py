#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Planning reads and writes stay with the current run's resolved store."""

import json
from copy import deepcopy

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.planning import InMemoryPlanStore, PlanItem

from linktools.ai.capability.planning import HarnessPlanning
from linktools.ai.capability import PydanticToolControlCapability

pytestmark = pytest.mark.asyncio


def _writing_model(content: str, captured: list) -> FunctionModel:
    called = False

    async def respond(messages, info):
        nonlocal called
        captured.append(deepcopy(messages))
        (tool,) = info.function_tools
        assert tool.name == "write_plan"
        assert "nothing changes" in tool.description
        schema = tool.parameters_json_schema
        assert schema["required"] == ["items"]
        items = schema["properties"]["items"]
        assert items["type"] == "array"
        item = items["items"]
        assert item["required"] == ["content"]
        assert set(item["properties"]) == {"content", "status"}
        assert item["properties"]["status"]["default"] == "pending"
        assert item["properties"]["status"]["enum"] == [
            "pending", "in_progress", "completed", "cancelled",
        ]
        if called:
            return ModelResponse(parts=[TextPart("done")])
        called = True
        return ModelResponse(parts=[ToolCallPart(
            "write_plan",
            {"items": [{"content": content}]},
            tool_call_id="write-current-plan",
        )])

    return FunctionModel(respond)


async def test_planning_capability_reuse_reads_and_writes_current_run_store() -> None:
    stores = {name: InMemoryPlanStore() for name in ("first", "second")}
    await stores["first"].set_items([PlanItem(content="first seed marker")])
    await stores["second"].set_items([PlanItem(content="second seed marker")])
    capability = HarnessPlanning.for_store_resolver(lambda ctx: stores[str(ctx.prompt)])
    agent = Agent(TestModel(), capabilities=[capability])
    for name in ("first", "second"):
        captured = []
        with agent.override(model=_writing_model(f"{name} result marker", captured)):
            await agent.run(name)
        assert f"{name} seed marker" in str(captured[0])
        other = "second" if name == "first" else "first"
        assert f"{other} seed marker" not in str(captured[0])
        assert f"{other} result marker" not in str(captured[0])
        (item,) = await stores[name].get_items()
        assert (item.content, item.status) == (f"{name} result marker", "pending")

    assert [item.content for item in await stores["first"].get_items()] == ["first result marker"]


@pytest.mark.parametrize(
    ("changes", "field", "reason", "correction"),
    [
        ({"id": "model-supplied"}, ".id", "host-generated", "Omit id"),
        ({"parent_id": None}, ".parent_id", "not supported", "Omit parent_id"),
        ({"depends_on": []}, ".depends_on", "not supported", "Omit depends_on"),
        ({"active_form": ""}, ".active_form", "not supported", "Omit active_form"),
        ({"DO_NOT_ECHO_ME": "DO_NOT_ECHO_ME"}, "", "unsupported", "Keep only content and status"),
        ({"content": " "}, ".content", "must not be blank", "Describe this step"),
        ({"parent_id": "first"}, ".parent_id", "not supported", "Omit parent_id"),
        ({"depends_on": ["first"]}, ".depends_on", "not supported", "Omit depends_on"),
        ({"status": "blocked"}, ".status", "blocked is not supported", "Use pending"),
    ],
)
async def test_invalid_plan_retries_before_changing_store(
    changes: dict[str, object], field: str, reason: str, correction: str,
) -> None:
    store = InMemoryPlanStore()
    await store.set_items([PlanItem(content="original plan")])
    calls = 0

    async def respond(messages, info):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ToolCallPart(
                "write_plan", json.dumps({"items": [
                    {"content": "first step"},
                    {"content": "second step", **changes},
                ]}), tool_call_id="invalid-plan",
            )])
        if calls == 2:
            assert [item.content for item in await store.get_items()] == ["original plan"]
            assert any(
                isinstance(part, ToolReturnPart)
                and part.outcome == "retried"
                and part.tool_call_id == "invalid-plan"
                and f"items[1]{field}:" in str(part.content)
                and "DO_NOT_ECHO_ME" not in str(part.content)
                and reason in str(part.content)
                and correction in str(part.content)
                for message in messages for part in message.parts
            )
            return ModelResponse(parts=[ToolCallPart(
                "write_plan", {"items": [{"content": "corrected plan", "status": "completed"}]},
                tool_call_id="valid-plan",
            )])
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(FunctionModel(respond), capabilities=[
        PydanticToolControlCapability(), HarnessPlanning.for_store_resolver(lambda _ctx: store),
    ])
    await agent.run("plan the work")
    assert calls == 3
    (item,) = await store.get_items()
    assert (item.content, item.status) == ("corrected plan", "completed")


async def test_planning_store_reopens_owner_state_without_owning_persistence(tmp_path) -> None:
    from linktools.ai.capability.planning import PlanningStore
    from linktools.ai.persistence import Persistence, PersistenceStorage
    from linktools.ai.persistence.planning import PlanStateStore

    storage = PersistenceStorage.from_root(tmp_path)
    async with Persistence.open("plan-owner", storage=storage) as persistence:
        store = persistence.execution.executions.state_store
        execution = PlanningStore(PlanStateStore(store, namespace="plan-owner", tenant_id="default",
                                  owner_kind="execution", owner_id="same-id"))
        session = PlanningStore(PlanStateStore(store, namespace="plan-owner", tenant_id="default",
                                owner_kind="session", owner_id="same-id"))
        await execution.set_items([PlanItem(content="execution step")])
        await session.set_items([PlanItem(content="session step")])
        assert [item.content for item in await execution.get_items()] == ["execution step"]
        assert (await session.get_plan())["items"] == [{"content": "session step", "status": "pending"}]
        assert persistence.ready
    async with Persistence.open("plan-owner", storage=storage) as persistence:
        restored = PlanningStore(PlanStateStore(persistence.execution.executions.state_store,
                                 namespace="plan-owner", tenant_id="default",
                                 owner_kind="execution", owner_id="same-id"))
        assert (await restored.get_plan())["revision"] == 1
        assert (await restored.get_item("item-1")).content == "execution step"
        await restored.update_item("item-1", content="continued")
        assert (await restored.get_plan())["revision"] == 2
        assert await restored.remove_item("item-1")
        assert await restored.get_items() == []
