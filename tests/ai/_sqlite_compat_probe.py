#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Write or test the SQLite compatibility baseline without a network model."""

import argparse
import asyncio
import inspect
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import asynccontextmanager, closing
from pathlib import Path

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import CompletedStreamedResponse
from pydantic_ai.models.function import FunctionModel

from linktools.ai.capability import AgentContext, SessionCapability
from linktools.ai.core import TenantAuthorizationPolicy
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

NAMESPACE = "sqlite-compat"
SCENARIOS = {"completed": True, "checkpoint-crash": True, "plain-crash": False}
ANSWER = "Synthetic compatibility answer"


class OfflineModel(FunctionModel):
    @asynccontextmanager
    async def request_stream(self, messages, model_settings, parameters, run_context=None):
        response = await self.request(messages, model_settings, parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=parameters, replay_events=True)


class Binding:
    route_id = "default"
    provider = "test"
    model_identity = "test:sqlite-compat"
    model_digest = "a" * 64
    contract = {"provider": "test", "model": "sqlite-compat"}

    def __init__(self, model):
        self.model = model

    def materialize(self):
        return self.model


class Authorization(TenantAuthorizationPolicy):
    pass


def features_for(scenario, mode, observed):
    checkpoints = SCENARIOS[scenario]

    async def marker(context: AgentContext[None]) -> str:
        observed["tool"] += 1
        if mode == "verify":
            raise AssertionError("Completed tool must not run again")
        return "synthetic-tool-result"

    async def model(messages, _info):
        observed["model"] += 1
        returns = [
            part for message in messages for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_call_id == "compat-tool-call"
        ]
        if checkpoints and not returns:
            if mode == "verify":
                raise AssertionError("Recover must see the persisted tool return")
            return ModelResponse(parts=[ToolCallPart("marker", {}, tool_call_id="compat-tool-call")])
        if returns:
            assert str(returns[-1].content) == "synthetic-tool-result", returns[-1]
        if mode == "write" and scenario.endswith("-crash"):
            # At this boundary, the previous model/tool step has returned and committed.
            os._exit(73)
        return ModelResponse(parts=[TextPart(ANSWER)])

    features = RuntimeFeatures(NAMESPACE)
    features.capability(SessionCapability(checkpoints=checkpoints), scope="runtime")
    if checkpoints:
        features.tool(marker)
    features.agent("default", model="default", allow_tools=("marker",) if checkpoints else (),
                   allow_skills=(), allow_subagents=())
    features.model("default", Binding(OfflineModel(model)))
    return features


async def run(database: Path, scenario: str, mode: str) -> None:
    observed = {"model": 0, "tool": 0}
    async with (
        Persistence.open(NAMESPACE, storage=PersistenceStorage.sqlite(database)) as state,
        Runtime.open(persistence=state, features=features_for(scenario, mode, observed),
                     authorization=Authorization()) as runtime,
    ):
        principal = runtime.default_principal
        if mode == "write":
            await runtime.sessions.create_turn_session(scenario, principal=principal, idempotency_key="create")
            turn = await runtime.sessions.start(scenario, "Synthetic compatibility prompt",
                                                agent="default", principal=principal, idempotency_key="send")
            result = await turn.wait_final(timeout_seconds=20)
            assert scenario == "completed", result.view
            assert result.status.value == "SUCCEEDED", result.view
            steps = await state.create_step_store()
            try:
                checkpoint = await steps.latest_snapshot(run_id=turn.key.turn_id)
                assert checkpoint is not None and checkpoint.state == "complete"
            finally:
                await steps.close()
            return

        read = runtime.history.turn_session
        previous = await read(scenario, principal=principal)
        turn_id = previous["session"]["active_turn_id"]
        if scenario == "completed":
            assert turn_id is None
            [entry] = previous["timeline"]["items"]
            turn_key = entry["turn_id"]
        else:
            assert turn_id is not None
            turn_key = turn_id
            with closing(sqlite3.connect(database)) as db, db:
                expired = db.execute("UPDATE ai_session_turns SET lease_until=0 WHERE turn_id=?", (turn_key.encode(),))
                assert expired.rowcount == 1
        steps = await state.create_step_store()
        try:
            checkpoint = await steps.latest_snapshot(run_id=turn_key)
            if SCENARIOS[scenario]:
                assert checkpoint is not None
                if scenario == "completed":
                    assert checkpoint.state == "complete"
                else:
                    assert any(isinstance(part, ToolReturnPart) and part.content == "synthetic-tool-result"
                               for message in checkpoint.messages for part in message.parts)
            else:
                assert checkpoint is None
        finally:
            await steps.close()

        if scenario != "completed":
            recover = runtime.sessions.recover_turn
            kwargs = {"mode": "resume"} if "mode" in inspect.signature(recover).parameters else {}
            assert await recover(scenario, turn_key, principal=principal, **kwargs)
            for _ in range(200):
                view = await runtime.history.turn_session_state(scenario, principal=principal)
                if view["active_turn_id"] is None:
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError("Recovered turn did not release session occupancy")

        view = await runtime.history.turn_session_state(scenario, principal=principal)
        assert view["active_turn_id"] is None
        terminal = await runtime.history.turn_result(scenario, turn_key, principal=principal)
        assert any(item["item_kind"] == "assistant" and item["content"] == ANSWER
                   for item in terminal["items"]), terminal
        assert terminal["status"] == "SUCCEEDED" and terminal["conversation_committed"], terminal
        assert observed == {"model": int(scenario != "completed"), "tool": 0}, observed
        print(json.dumps({"scenario": scenario, "turn_id": turn_key, "status": "SUCCEEDED", **observed}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("write", "verify"))
    parser.add_argument("database", type=Path)
    parser.add_argument("scenario", choices=tuple(SCENARIOS))
    args = parser.parse_args()
    if args.mode == "write":
        asyncio.run(run(args.database, args.scenario, "write"))
    else:
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "session-checkpoint.sqlite"
            shutil.copyfile(args.database, copy)
            asyncio.run(run(copy, args.scenario, "verify"))


if __name__ == "__main__":
    main()
