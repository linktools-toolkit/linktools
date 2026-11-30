#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Turn diagnostics are opt-in independently of global debug logging."""

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart

from linktools.ai.core import ExecutionStatus
from linktools.ai.observe import turn_diagnostics
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures
from linktools.core import environ

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features
from .test_canonical_turn_subagents import _HostAuthorization


@pytest.mark.asyncio
@pytest.mark.parametrize("phase_logging", (None, False, True), ids=("omitted", "off", "on"))
async def test_turn_phase_measurement_requires_session_opt_in(
    tmp_path: Path, phase_logging: bool | None, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(environ, "debug", True)
    caplog.set_level("INFO", logger=turn_diagnostics._logger.name)

    def sample_memory() -> int:
        assert phase_logging is True, "disabled diagnostics must not sample memory"
        return 4096

    def unexpected_timer() -> int:
        pytest.fail("disabled diagnostics must not read phase timers")

    monkeypatch.setattr(turn_diagnostics, "_rss_kib", sample_memory)
    if phase_logging is not True:
        monkeypatch.setattr(turn_diagnostics, "monotonic_ns", unexpected_timer)
        monkeypatch.setattr(turn_diagnostics, "process_time_ns", unexpected_timer)

    async def model(_messages, _info):
        return ModelResponse(parts=[TextPart("test response")])

    defaults = {} if phase_logging is None else {"session": {"phase_logging": phase_logging}}
    features = model_features(_Models(_UsageFunctionModel(model)), RuntimeFeatures(defaults=defaults))
    features.agent("default", model="default")
    async with (
        Persistence.open("turn-diagnostics", storage=PersistenceStorage.sqlite(tmp_path / "state.db")) as state,
        Runtime.open(persistence=state, features=features, authorization=_HostAuthorization()) as runtime,
    ):
        principal = runtime.default_principal
        await runtime.sessions.create_turn_session("session", principal=principal)
        turn = await runtime.sessions.start_turn(
            "session", "private test prompt", agent="default", principal=principal, idempotency_key="turn",
        )
        assert (await turn.wait_final(timeout_seconds=5)).status is ExecutionStatus.SUCCEEDED

    logs = [record.getMessage() for record in caplog.records if record.name == turn_diagnostics._logger.name]
    if phase_logging is True:
        assert any("rss_kib=4096" in line and "elapsed_ms=" in line and "process_cpu_ms=" in line
                   for line in logs)
        assert all("private test prompt" not in line for line in logs)
    else:
        assert not logs
