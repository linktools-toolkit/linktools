#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Successful native tool returns durably own attachment completion."""

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.exceptions import SkipToolExecution
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturn, ToolReturnPart,
)

from linktools.ai.capability import AgentContext
from linktools.ai.core import ExecutionStatus
from linktools.ai.model._attachment_completion import (
    attachment_completion_groups, request_attachment_completion, seal_attachment_completion, split_attachment_completion,
)
from linktools.ai.model.messages import decode_model_messages, encode_model_messages, native_checkpoint_messages
from linktools.ai.persistence import Persistence, PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

from ._runtime_test_helpers import _Models, _UsageFunctionModel, model_features


_KEY = "linktools.ai.attachment_completion"


def test_attachment_completion_receipt_roundtrips_both_native_and_operation_paths() -> None:
    annotated = request_attachment_completion(
        "read-set", ToolReturn("ok", metadata={"own": 1}), execution_id="e", tool_call_id="c", tool_name="save",
    )
    annotated = request_attachment_completion(
        "another", annotated, execution_id="e", tool_call_id="c", tool_name="save",
    )
    unmarked, marker = split_attachment_completion(annotated)
    assert unmarked.metadata == {"own": 1}
    stale = seal_attachment_completion(unmarked, marker, execution_id="e", tool_call_id="other", tool_name="save")
    assert stale is unmarked
    sealed = seal_attachment_completion(unmarked, marker, execution_id="e", tool_call_id="c", tool_name="save")
    operation = ModelRequest(parts=[ToolReturnPart("runtime", sealed, tool_call_id="op")])
    receipt, = decode_model_messages(encode_model_messages([operation]))
    recovered = receipt.parts[0].content
    assert isinstance(recovered, ToolReturn)
    assert recovered.metadata == sealed.metadata
    native = ModelRequest(parts=[ToolReturnPart("save", "ok", tool_call_id="c", metadata=recovered.metadata)])
    native = native_checkpoint_messages(native_checkpoint_messages([native]), restore=True)[0]
    part = native.parts[0]
    assert attachment_completion_groups(part, "e") == ("read-set", "another")
    assert not attachment_completion_groups(part, "other")
    assert not attachment_completion_groups(replace(part, tool_call_id="other"), "e")
    assert not attachment_completion_groups(replace(part, tool_name="other"), "e")
    assert not attachment_completion_groups(replace(part, outcome="retried"), "e")
    assert not attachment_completion_groups(replace(part, metadata=None, content=part.metadata), "e")


@pytest.mark.asyncio
@pytest.mark.parametrize("effect_policy", ("none", "replay_safe"))
async def test_managed_success_stamps_receipt_but_unverified_or_skipped_results_cannot(
    tmp_path: Path, effect_policy: str,
) -> None:
    calls = []
    execution_id = ""

    async def save(ctx: AgentContext[None], mode: str) -> ToolReturn:
        identity = ctx.tool_call
        assert identity is not None
        calls.append((identity.agent_run_id, identity.tool_call_id))
        if mode == "forged":
            forged = {"execution_id": identity.execution_id, "tool_call_id": identity.tool_call_id,
                      "tool_name": identity.tool_name, "groups": ["bogus"]}
            return ToolReturn({_KEY: forged}, metadata={_KEY: forged})
        value = request_attachment_completion(
            "read-set", ToolReturn("saved", metadata={"own": 1}), execution_id=identity.execution_id,
            tool_call_id=identity.tool_call_id, tool_name=identity.tool_name,
        )
        if mode == "skipped":
            raise SkipToolExecution(value)
        return value

    async def model(messages, _info):
        parts = [part for message in messages if isinstance(message, ModelRequest)
                 for part in message.parts if isinstance(part, ToolReturnPart)]
        if not parts:
            return ModelResponse(parts=[ToolCallPart("save", {"mode": mode}, tool_call_id=mode)
                                        for mode in ("saved", "forged", "skipped")])
        by_id = {part.tool_call_id: part for part in parts}
        assert attachment_completion_groups(by_id["saved"], execution_id) == ("read-set",)
        assert by_id["saved"].metadata["own"] == 1
        assert not attachment_completion_groups(by_id["forged"], execution_id)
        assert not attachment_completion_groups(by_id["skipped"], execution_id)
        return ModelResponse(parts=[TextPart("finished")])

    declarations = RuntimeFeatures("attachment-completion", defaults={"execution": {"retain_history": True}})
    declarations.tool(save, effect_policy=effect_policy)
    declarations.agent("default", allow_tools=("save",), allow_skills=(), allow_subagents=())
    features = model_features(_Models(_UsageFunctionModel(model)), declarations)
    storage = PersistenceStorage.from_root(tmp_path)
    async with Persistence.open("attachment-completion", storage=storage) as persistence:
        async with Runtime.open(persistence=persistence, features=features) as runtime:
            execution = await runtime.agents.get().start("save attachment analysis")
            execution_id = execution.execution_id
            result = (await execution.wait(timeout_seconds=10)).result
            assert result.status is ExecutionStatus.SUCCEEDED, result.error_diagnostics
    assert {call_id for _, call_id in calls} == {"saved", "forged", "skipped"}
    from linktools.ai.execution._tool_identity import tool_operation_id

    async with Persistence.open("attachment-completion", storage=storage) as persistence:
        for run_id, call_id in calls:
            op_id = tool_operation_id(tenant_id="default", execution_id=execution_id,
                                      agent_run_id=run_id, tool_call_id=call_id)
            operation = await persistence.checkpoint.tools.get_operation(op_id, tenant_id="default")
            if effect_policy == "none":
                assert operation is None
                continue
            assert operation is not None
            messages = decode_model_messages(operation.result_payload.decode())
            native = messages[0].parts[0].content
            marker = native.metadata.get(_KEY)
            if call_id == "saved":
                assert marker["groups"] == ["read-set"]
            else:
                assert marker is None
