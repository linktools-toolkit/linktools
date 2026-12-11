#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Skill discovery and subagent instruction contracts."""
from linktools.ai.model import create_model_binding

import pytest
from pydantic_ai.messages import InstructionPart

from linktools.ai.agent import AgentCompiler
from linktools.ai.asset import AssetKey, AssetStore, InMemoryAssetBackend
from linktools.ai.capability import (
    AssetCapability,
    SkillCapability,
    SkillDefinition,
    SubagentCapability,
)
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.capability._skill_source import SkillSourceRegistry
from linktools.ai.core import JsonValue
from linktools.ai.errors import AIError, ErrorCode

from linktools.ai.spec import AgentSpec, AgentSpecCodec, SkillSpec, SubagentRef
from linktools.ai.storage import StorageOverlay


def _skill(identity: str, content: str) -> SkillDefinition:
    return SkillDefinition(SkillSpec(identity, content))


@pytest.mark.asyncio
@pytest.mark.parametrize("available", (False, True))
async def test_group_agent_skill_requirements_survive_capture(
    available: bool,
) -> None:
    backend = InMemoryAssetBackend()
    store = AssetStore(StorageOverlay(backend, writer=backend))
    await store.initialize()
    try:
        if available:
            await store.put(
                AssetKey("skill", "guide/SKILL.md"),
                b"---\nname: guide\ndescription: Follow the guide.\n---\nguide instructions",
            )
        group: RuntimeFeatures[object] = RuntimeFeatures("application")
        group_assets = AssetCapability(store)
        group.capability(group_assets, scope="runtime")
        selections = ["guide", "guide"]
        declared = group.agent("agent", allow_skills=selections)
        selections.clear()
        capture = await group.resolve()
        captured = next(item.value for item in capture.contributions if item.kind == "agent")
        assert isinstance(captured, AgentSpec)
        assert captured.allow_skills == declared.allow_skills == ("guide",)
        compiler = AgentCompiler(
            models={"default": create_model_binding(api='openai', model="unused-offline-model")},
            candidates=capture.contributions,
            agents={captured.id: captured},
        )
        compiled = compiler.compile(captured)
        assert compiled.spec.allow_skills == ("guide",)
        assert tuple(skill.id for skill in compiled.skill_definitions) == (("guide",) if available else ())
    finally:
        await store.close()


def test_agent_spec_skill_selection_codec_round_trips() -> None:
    codec = AgentSpecCodec()
    spec = AgentSpec("agent", allow_skills=("z", "a", "z"))
    assert spec.allow_skills == ("a", "z")
    payload = codec.to_contract_payload(spec)
    assert payload["version"] == 1
    assert payload["allow_skills"] == ["a", "z"]
    assert codec.from_payload(payload) == spec


def test_agent_spec_codec_rejects_unknown_version() -> None:
    payload = AgentSpecCodec().to_contract_payload(AgentSpec("agent"))
    with pytest.raises(AIError) as error:
        AgentSpecCodec().from_payload({**payload, "version": 2})
    assert error.value.code is ErrorCode.STORAGE_VERSION_UNSUPPORTED


@pytest.mark.asyncio
async def test_skill_catalog_defers_instruction_bodies_until_requested() -> None:
    capability = SkillCapability(
        (_skill("z", "z-content"), _skill("a", "a-content")),
        SkillSourceRegistry(),
    )
    guide = capability.get_instructions()
    assert isinstance(guide, InstructionPart)
    instructions = guide.content
    assert "### Available skills" in instructions
    assert "load_skill" in instructions
    assert "added or edited" not in instructions
    assert instructions.index("- `a`") < instructions.index("- `z`")
    assert "Available skill a" not in instructions
    assert "a-content" not in instructions
    assert "z-content" not in instructions
    assert (await capability.load_skill("a"))["instructions"] == "a-content"
    assert (await capability.load_skill("z"))["instructions"] == "z-content"


def test_skill_capability_without_skills_has_no_instructions() -> None:
    assert SkillCapability((), SkillSourceRegistry()).get_instructions() is None


@pytest.mark.parametrize("available", (False, True))
def test_subagent_capability_hook_exposes_delegation_instructions(available: bool) -> None:
    async def delegate(
        ref: SubagentRef,
        task: str,
        *,
        files: tuple[str, ...],
        invocation_id: str,
    ) -> dict[str, JsonValue]:
        raise AssertionError("Reading instructions must not delegate a task")

    capability = SubagentCapability(
        (SubagentRef("agent", "reviewer"),) if available else (),
        delegate,
        {"reviewer": "Review the proposed changes"} if available else {},
    )
    instructions = capability.get_instructions()
    if available:
        assert isinstance(instructions, InstructionPart)
        assert "delegate_task" in instructions.content
        assert "- `reviewer`: Review the proposed changes" in instructions.content
    else:
        assert instructions is None



def test_tool_prompt_can_be_shared_without_runtime() -> None:
    from linktools.ai.capability import ToolPrompt

    async def delegate(*args, **kwargs):
        raise AssertionError("Rendering tool guidance must not delegate")

    prompt = ToolPrompt()
    skills = SkillCapability((_skill("guide", "unloaded text"),), SkillSourceRegistry())
    agents = SubagentCapability(
        (SubagentRef("agent", "reviewer"),), delegate, {"reviewer": "Review evidence."},
    )
    prompt.collect(skills)
    prompt.collect(agents)
    assert skills.get_instructions() is not None and agents.get_instructions() is not None
    rendered = prompt.render()
    assert rendered is not None
    assert rendered.count("## Tool usage") == 1
    assert "- `guide`" in rendered and "- `reviewer`: Review evidence." in rendered
    assert "unloaded text" not in rendered
    assert rendered == prompt.render()


def test_tool_guide_places_discovery_first_without_sorting_other_sections_by_name() -> None:
    from linktools.ai.capability import BaseCapability, ToolPrompt, ToolUsage

    class ExampleUsage(BaseCapability[object]):
        def __init__(self, title: str) -> None:
            self.title = title

        def get_tool_usage(self) -> ToolUsage:
            return ToolUsage(title=self.title, tools={"write_example": "Write it.", "read_example": "Read it."})

    async def delegate(*args, **kwargs):
        raise AssertionError("Rendering tool guidance must not delegate")

    prompt = ToolPrompt()
    prompt.collect(ExampleUsage("zulu"))
    prompt.collect(SubagentCapability((SubagentRef("agent", "reviewer"),), delegate))
    prompt.collect(ExampleUsage("alpha"))
    prompt.collect(SkillCapability((_skill("guide", "body"),), SkillSourceRegistry()))
    rendered = prompt.render()
    assert rendered is not None
    sections = [line for line in rendered.splitlines() if line.startswith("### ")]
    assert sections == ["### Available skills", "### Available subagents", "### zulu", "### alpha"]
    assert rendered.index("`write_example`") < rendered.index("`read_example`")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("generic", "dedicated", "inherit_default"),
    ((True, True, False), (False, True, False), (True, False, False), (False, False, True)),
    ids=("mixed", "dedicated-only", "generic-only", "inherited-default-only"),
)
async def test_subagent_guidance_matches_available_delegation_routes(
    generic: bool, dedicated: bool, inherit_default: bool,
) -> None:
    async def delegate(
        ref: SubagentRef, task: str, *, files: tuple[str, ...], invocation_id: str,
    ) -> dict[str, JsonValue]:
        raise AssertionError("Reading instructions must not delegate a task")

    plain = SubagentRef("agent", "reviewer")
    typed = SubagentRef("agent", "summarizer")
    capability = SubagentCapability().for_runtime(
        (*((plain,) if generic else ()), *((typed,) if dedicated else ())),
        delegate,
        descriptions={
            **({plain.id: "Review the proposed changes."} if generic else {}),
            **({typed.id: "Summarize the selected document."} if dedicated else {}),
        },
        default_ref=plain if inherit_default else None,
        wrap_toolset=None,
        input_schemas={typed.id: {"type": "object", "properties": {}}} if dedicated else None,
    )
    instructions = capability.get_instructions()
    assert instructions is not None
    guide = instructions.content

    assert ("- `delegate_task`:" in guide) is (generic or inherit_default)
    assert ("Pass one of these exact IDs as `id`:" in guide) is generic
    assert ("- `reviewer`: Review the proposed changes." in guide) is generic
    assert ("Omit `id`" in guide) is inherit_default
    assert ("- `delegate_task__summarizer`: Call directly:" in guide) is dedicated
    assert ("Call the returned `tool` directly when present." in guide) is dedicated
    assert guide.count("Summarize the selected document.") == int(dedicated)
    assert ("- `summarizer`:" in guide) is False

    assert await capability.list_subagents() == [
        *([{"id": plain.id, "description": "Review the proposed changes."}] if generic else []),
        *([{
            "id": typed.id, "description": "Summarize the selected document.",
            "tool": "delegate_task__summarizer",
        }] if dedicated else []),
    ]
