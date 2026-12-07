#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable Skill and Subagent declaration contracts."""
from linktools.ai.model import create_model_binding

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic_ai.messages import InstructionPart

from linktools.ai.agent import (
    AgentBindingContract,
    AgentCatalog,
    AgentCompiler,
)
from linktools.ai.capability import (
    CapabilityContribution,
    SkillCapability,
    SkillDefinition,
    SkillSourceRegistry,
)
from linktools.ai.core import ExecutionStatus, Principal, UsageMetrics
from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.execution import ExecutionHandle, ExecutionResult
from linktools.ai.model import validate_model_inputs
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.test import TestModel
from linktools.ai.runtime._subagent import SubagentDispatcher
from linktools.ai.spec import (
    CapabilityRef,
    AgentSpec,
    AgentSpecCodec,
    SkillSpecAdapter,
    SkillSpec,
    SkillSpecCodec,
)

_FIXTURES = Path(__file__).with_name("fixtures")


def _load_json(name: str) -> dict[str, object]:
    value = json.loads((_FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _compiler(agents: dict[str, AgentSpec]) -> AgentCompiler:
    return AgentCompiler(
        models={"default": create_model_binding(api='openai', model="gpt-test")},
        candidates=(),
        agents=agents,
    )


def test_v1_skill_wire_and_capability_reference_round_trip() -> None:
    wire = (
        (_FIXTURES / "skill_spec_v1_golden.json")
        .read_text(encoding="utf-8")
        .strip()
        .encode("utf-8")
    )
    decoded = SkillSpecCodec().decode(wire)
    assert decoded == SkillSpec("legacy", "legacy instructions")
    assert SkillSpecCodec().encode(decoded) == wire

    definition = SkillDefinition(decoded)
    candidate = CapabilityContribution.from_declaration(definition)
    fixture = _load_json("skill_capability_ref_v1_golden.json")
    reference = CapabilityRef.from_payload(fixture)
    assert reference == CapabilityRef(candidate.kind, candidate.id, candidate.revision)
    assert reference.to_payload() == fixture
    assert SkillDefinition.from_contract(definition.contract) == definition
    assert definition.contract == {
        "version": 1,
        "id": "legacy",
        "revision": 1,
        "content": "legacy instructions",
    }


def test_v1_binding_restores_from_explicitly_registered_matching_contract() -> None:
    payload = _load_json("agent_binding_subagent_v1_golden.json")
    binding_contract = AgentBindingContract.from_payload(payload)
    current_model = create_model_binding(api='openai',
        model="gpt-test", input_types=["mime:text/plain"],
    )
    assert payload["model_contract"] == dict(current_model.contract)

    class RegisteredBinding:
        route_id = "default"
        provider = "openai"
        model_identity = "openai:gpt-test"
        contract = dict(payload["model_contract"])

        def materialize(self) -> TestModel:
            return TestModel()

    models = {"default": RegisteredBinding()}
    compiler = AgentCompiler(
        models=models, candidates=(),
        agents={
            "parent": AgentSpec("parent", allow_subagents=("child",)),
            "child": AgentSpec("child", allow_subagents=()),
        },
    )

    restored = compiler.restore(binding_contract)

    assert restored.binding_digest == binding_contract.binding_digest
    assert restored.binding_contract.subagent_ids == ("child",)
    assert restored.binding_contract.subagents[0].to_payload() == {
        "kind": "agent",
        "id": "child",
        "revision": 1,
    }
    assert restored.binding_contract.to_payload() == payload
    assert validate_model_inputs(
        restored.compiled_agent.model, BinaryContent(b"document", media_type="text/plain"),
    ) is None
    with pytest.raises(AIError):
        validate_model_inputs(restored.compiled_agent.model,
                              BinaryContent(b"image", media_type="image/png"))


def test_durable_subagent_binding_does_not_fall_back_to_current_catalog() -> None:
    agents = {
        "parent": AgentSpec("parent", allow_subagents=("child",)),
        "child": AgentSpec("child", allow_subagents=()),
    }
    compiler = _compiler(agents)
    catalog = AgentCatalog(
        {
            agent_id: compiler.compile(spec)
            for agent_id, spec in agents.items()
        }
    )
    binding = compiler.bind(catalog.root_agent("parent"))
    dispatcher = SubagentDispatcher(
        catalog,
        compiler,
        object(),  # type: ignore[arg-type]
    )

    with pytest.raises(AIError) as raised:
        dispatcher.delegate_for(
            parent_execution_id="parent-execution",
            parent_producer_generation=1,
            root_execution_id="parent-execution",
            memory_scope=None,
            principal=Principal("principal", "tenant"),
            refs=binding.binding_contract.subagents,
            binding=binding,
            mode="run",
            require_frozen_bindings=True,
        )

    assert raised.value.code is ErrorCode.CAPABILITY_REQUIRED_MISSING
    assert callable(
        dispatcher.delegate_for(
            parent_execution_id="parent-execution",
            parent_producer_generation=1,
            root_execution_id="parent-execution",
            memory_scope=None,
            principal=Principal("principal", "tenant"),
            refs=binding.binding_contract.subagents,
            binding=binding,
            mode="run",
            require_frozen_bindings=False,
        )
    )


def test_future_binding_contract_version_is_rejected() -> None:
    payload = _load_json("agent_binding_subagent_v1_golden.json")
    payload["version"] = 2
    with pytest.raises(AIError) as raised:
        AgentBindingContract.from_payload(payload)
    assert raised.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED

def test_skill_and_agent_use_v1_declaration_contracts() -> None:
    skill = SkillSpec("review", "instructions", "Review changes")
    assert SkillSpecCodec().to_contract_payload(skill) == {
        "version": 1,
        "id": "review",
        "revision": 1,
        "content": "instructions",
        "description": "Review changes",
    }
    assert SkillSpecCodec().decode(SkillSpecCodec().encode(skill)) == skill

    plain = AgentSpec("agent")
    described = AgentSpec("agent", description="Worker")
    assert AgentSpecCodec().to_contract_payload(plain) == AgentSpecCodec().to_contract_payload(described)
    assert AgentSpecCodec().to_wire_payload(described)["description"] == "Worker"


def test_future_skill_contract_version_is_unsupported() -> None:
    with pytest.raises(AIError) as error:
        SkillDefinition.from_contract(
            {
                "version": 2,
                "id": "review",
                "content": "instructions",
            },
        )
    assert error.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


def test_skill_markdown_preserves_description_and_rejects_mismatch() -> None:
    content = "---\nname: review\ndescription: Review changes\n---\n\nDo the review.\n"
    adapter = SkillSpecAdapter()
    decoded = adapter.decode_markdown(content.encode("utf-8"))
    assert decoded.description == "Review changes"
    assert adapter.encode_markdown(decoded) == content.encode("utf-8")

    with pytest.raises(AIError) as error:
        adapter.encode_markdown(SkillSpec("review", content, "Different description"))
    assert error.value.code is ErrorCode.ASSET_CONTENT_MISMATCH


@pytest.mark.asyncio
async def test_skill_markdown_metadata_round_trips_without_changing_instructions_or_identity() -> None:
    content = (
        "---\nname: review\nmetadata:\n"
        "  author: Mei\n  version: 2\n  '': retained\n"
        "  flags: [true, null, 1.5]\n"
        "  options: {enabled: false, '': retained}\n"
        "description: Review changes\n---\n\nDo the review.\n"
    )
    adapter = SkillSpecAdapter()
    local = adapter.decode_markdown(content.encode("utf-8"))
    expected = {
        "author": "Mei",
        "version": 2,
        "": "retained",
        "flags": [True, None, 1.5],
        "options": {"enabled": False, "": "retained"},
    }
    assert dict(local.metadata) == expected
    assert adapter.encode_markdown(local) == content.encode("utf-8")
    with pytest.raises(AIError) as mismatch:
        adapter.encode_markdown(SkillSpec("review", content, "Review changes", {"author": "Other"}))
    assert mismatch.value.code is ErrorCode.ASSET_CONTENT_MISMATCH

    spec = adapter.decode_markdown(
        content.encode("utf-8"),
        logical_id="team/review",
    )
    assert dict(spec.metadata) == expected
    assert adapter.encode_markdown(
        spec,
        logical_id="team/review",
    ) == content.encode("utf-8")
    wire_codec = SkillSpecCodec()
    assert wire_codec.decode(wire_codec.encode(spec)) == spec
    definition = SkillDefinition(spec)
    assert SkillDefinition.from_contract(definition.contract) == definition

    changed_metadata = SkillDefinition(
        adapter.decode_markdown(
            content.replace("version: 2", "version: 3").encode(),
            logical_id="team/review",
        )
    )
    changed_body = SkillDefinition(
        adapter.decode_markdown(
            content.replace("Do the review.", "Review carefully.").encode(),
            logical_id="team/review",
        )
    )
    without_metadata = SkillDefinition(
        adapter.decode_markdown(
            b"---\nname: review\ndescription: Review changes\n---\n\nDo the review.\n",
            logical_id="team/review",
        )
    )
    assert definition.model_content == changed_metadata.model_content
    assert definition.model_content == without_metadata.model_content
    assert "metadata:" not in definition.model_content
    assert "author: Mei" not in definition.model_content
    assert wire_codec.to_contract_payload(spec)["content"] == definition.model_content
    assert (
        CapabilityContribution.from_declaration(definition).revision
        == CapabilityContribution.from_declaration(changed_metadata).revision
    )
    assert (
        CapabilityContribution.from_declaration(definition).revision
        == CapabilityContribution.from_declaration(without_metadata).revision
    )
    assert (
        CapabilityContribution.from_declaration(definition).revision
        == CapabilityContribution.from_declaration(changed_body).revision
    )
    revised_body = SkillDefinition(
        SkillSpec(
            changed_body.spec.id,
            changed_body.spec.content,
            changed_body.spec.description,
            changed_body.spec.metadata,
            revision=2,
        )
    )
    assert (
        CapabilityContribution.from_declaration(definition).revision
        != CapabilityContribution.from_declaration(revised_body).revision
    )

    capability = SkillCapability(
        (definition,),
        SkillSourceRegistry(),
    )
    instructions = capability.get_instructions()
    assert isinstance(instructions, InstructionPart)
    assert "Do the review." not in instructions.content
    assert "author: Mei" not in instructions.content
    root = await capability.load_skill(definition.id)
    assert root["instructions"] == definition.model_content


def test_skill_markdown_maps_reserved_revision_metadata() -> None:
    content = (
        "---\nname: review\nmetadata:\n"
        "  linktools-revision: 3\n"
        "  author: Mei\n"
        "description: Review changes\n---\n\nReview.\n"
    )
    adapter = SkillSpecAdapter()
    skill = adapter.decode_markdown(content.encode("utf-8"))

    assert skill.revision == 3
    assert dict(skill.metadata) == {"author": "Mei"}
    assert adapter.encode_markdown(skill) == content.encode("utf-8")
    definition = SkillDefinition(skill)
    baseline = SkillDefinition(
        SkillSpec(
            skill.id,
            skill.content,
            skill.description,
            skill.metadata,
            revision=2,
        )
    )
    assert (
        CapabilityContribution.from_declaration(definition).revision
        != CapabilityContribution.from_declaration(baseline).revision
    )


def test_skill_flow_frontmatter_metadata_does_not_change_identity() -> None:
    adapter = SkillSpecAdapter()
    plain = SkillDefinition(
        adapter.decode_markdown(
            b"---\n{name: review, description: Review changes}\n---\nReview.\n"
        )
    )
    annotated = SkillDefinition(
        adapter.decode_markdown(
            b"---\n{name: review, description: Review changes, "
            b"metadata: {author: Mei}}\n---\nReview.\n"
        )
    )
    assert plain.model_content == annotated.model_content
    assert (
        CapabilityContribution.from_declaration(plain).revision
        == CapabilityContribution.from_declaration(annotated).revision
    )


def test_markdown_metadata_rejects_non_json_values() -> None:
    with pytest.raises(AIError) as error:
        SkillSpecAdapter().decode_markdown(
            b"---\nname: review\ndescription: Review changes\n"
            b"metadata: {published: 2026-01-02}\n---\nReview.\n"
        )
    assert error.value.code is ErrorCode.OUTPUT_CONTRACT_INVALID


@pytest.mark.asyncio
@pytest.mark.parametrize("admission", ("start", "replay", "conflict"))
async def test_subagent_delegate_captures_worker_generation_without_changing_identity(
    admission: str,
) -> None:
    agents = {
        "parent": AgentSpec("parent", allow_subagents=("child",)),
        "child": AgentSpec("child", allow_subagents=()),
    }
    compiler = _compiler(agents)
    catalog = AgentCatalog({key: compiler.compile(spec) for key, spec in agents.items()})
    binding = compiler.bind(catalog.root_agent("parent"))
    handle = ExecutionHandle("child-execution")
    replay_results = {
        "start": [None, None],
        "replay": [handle, handle],
        "conflict": [None, handle, None, handle],
    }
    execution = SimpleNamespace(
        replay_subagent=AsyncMock(side_effect=replay_results[admission]),
        start_subagent=AsyncMock(
            return_value=handle,
            side_effect=(
                AIError(ErrorCode.IDEMPOTENCY_CONFLICT)
                if admission == "conflict" else None
            ),
        ),
        wait=AsyncMock(return_value=ExecutionResult(
            handle.execution_id, ExecutionStatus.SUCCEEDED, {}, UsageMetrics(),
        )),
    )
    dispatcher = SubagentDispatcher(catalog, compiler, execution)  # type: ignore[arg-type]
    delegates = [
        dispatcher.delegate_for(
            parent_execution_id="parent-execution",
            parent_producer_generation=generation,
            root_execution_id="parent-execution",
            memory_scope=None,
            principal=Principal("principal", "tenant"),
            refs=binding.binding_contract.subagents,
            binding=binding,
            mode="run",
        )
        for generation in (7, 8)
    ]

    # The old delegate remains bound to its worker even after a successor exists.
    for delegate in delegates:
        result = await delegate(
            binding.binding_contract.subagents[0], "inspect", files=(), invocation_id="same-call",
        )
        assert result["execution_id"] == handle.execution_id

    replay_calls = execution.replay_subagent.await_args_list
    expected_generations = [7, 7, 8, 8] if admission == "conflict" else [7, 8]
    assert [call.kwargs["parent_producer_generation"] for call in replay_calls] == expected_generations
    assert len({call.kwargs["idempotency_key"] for call in replay_calls}) == 1
    start_calls = execution.start_subagent.await_args_list
    if admission != "replay":
        assert [call.kwargs["parent_producer_generation"] for call in start_calls] == [7, 8]
        assert start_calls[0].args[1] == start_calls[1].args[1]
