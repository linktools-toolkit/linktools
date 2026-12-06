#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent admission and recovery bind a single exact recording declaration."""

from collections.abc import Mapping

import pytest

from linktools.ai.agent import AgentCatalog, AgentCompiler, AgentRecordRule
from linktools.ai.core import ExecutionStatus
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.model import create_model_binding
from linktools.ai.runtime._agent_binding_resolver import _AgentBindingResolver
from linktools.ai.spec import AgentRecordRef, AgentSpec


@pytest.mark.asyncio
async def test_recording_uses_one_observation_and_restores_the_admitted_revision() -> None:
    def compiler(revision: int) -> AgentCompiler:
        return AgentCompiler(
            models={"default": create_model_binding(api="openai", model="test")},
            candidates=(),
            agents={"audit": AgentSpec(
                "audit", record={"refs": AgentRecordRef("refs", revision=revision, return_on=("failed",))},
            )},
        )

    old = AgentRecordRule(id="refs", schema={"type": "integer"}, initial=1, on_committed={})
    new = AgentRecordRule(id="refs", revision=2, schema={"type": "integer"}, initial=2, on_committed={})
    sources = iter((
        (compiler(1), {("refs", 1): old}),
        (compiler(2), {("refs", 1): old, ("refs", 2): new}),
        (compiler(2), {("refs", 2): new}),
    ))

    async def current() -> tuple[AgentCompiler, Mapping[tuple[str, int], AgentRecordRule]]:
        return next(sources)

    resolver = _AgentBindingResolver(AgentCatalog({}), compiler(2), current_source=current)
    admitted = await resolver.resolve_agent("audit")
    assert admitted.recording is not None
    assert admitted.recording.initial() == {"refs": 1}
    assert admitted.recording.receipt(ExecutionStatus.SUCCEEDED, {"refs": 1}) == {}
    assert admitted.recording.receipt(ExecutionStatus.FAILED, {"refs": 1}) == {"data": {"refs": 1}}

    restored = await resolver.restore(admitted.binding_contract)
    assert restored.recording is not None
    assert restored.recording.initial() == {"refs": 1}
    assert restored.binding_digest == admitted.binding_digest

    with pytest.raises(AIError) as missing:
        await resolver.restore(admitted.binding_contract)
    assert missing.value.code is ErrorCode.CAPABILITY_RESOLUTION_INVALID
