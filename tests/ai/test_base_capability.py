#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Native capabilities share tool guidance without an inheritance-order contract."""

import pytest
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionPart, ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.tools import RunContext

from linktools.ai.capability import BaseCapability, ToolPrompt, ToolPromptCapability, ToolUsage


class _Evidence(BaseCapability[object]):
    id = "evidence"

    def __copy__(self):
        raise AssertionError("Prompt composition must use the original capability.")

    def get_instructions(self):
        async def existing(ctx: RunContext[object]) -> str:
            return "Existing dynamic instruction."

        guidance = super().get_instructions()
        ordinary = (InstructionPart(content="Existing static instruction.", name="existing"),
                    existing, "Evidence-specific instruction.")
        return (guidance, *ordinary) if guidance is not None else ordinary

    def get_tool_usage(self) -> ToolUsage:
        return ToolUsage(
            title="Evidence",
            description="Work with evidence already linked to this audit.",
            entries={"primary": "Primary evidence collection."},
            tools={"read_evidence": "Use the returned evidence ID.",
                   "save_evidence": "Keep the conclusion short."},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [None, {"read_evidence"}, set()])
async def test_base_capability_preserves_native_instructions(selected):
    seen = []

    async def provider(messages, info):
        seen.extend(info.model_request_parameters.instruction_parts or ())
        return ModelResponse(parts=[TextPart("done")])

    original = _Evidence()
    prompt = ToolPrompt()
    capabilities: list[AbstractCapability[object]] = [original]
    if selected is not None:
        prompt.collect(original, available=selected)
        capabilities.append(ToolPromptCapability(prompt))
    agent = Agent(FunctionModel(provider), capabilities=capabilities)
    assert (await agent.run("go")).output == "done"
    assert any(part.content == "Existing static instruction." and part.name == "existing" for part in seen)
    assert any(part.content == "Existing dynamic instruction." for part in seen)
    assert any(part.content == "Evidence-specific instruction." for part in seen)
    guides = [part.content for part in seen if "## Tool usage" in part.content]
    if selected == set():
        assert guides == []
    else:
        guide, = guides
        assert guide.startswith("## Tool usage\n\n### Evidence\n\nWork with evidence")
        assert "- `primary`: Primary evidence collection." in guide
        assert "**Tools**" in guide
        assert "- `read_evidence`: Use the returned evidence ID." in guide
        assert ("- `save_evidence`: Keep the conclusion short." in guide) is (selected is None)
    assert "save_evidence" in str(original.get_instructions())


@pytest.mark.asyncio
async def test_built_in_capability_directories_share_a_prompt_but_not_preload_bodies():
    from linktools.ai.capability import SkillCapability, SkillDefinition, SkillSourceRegistry, SubagentCapability
    from linktools.ai.spec import SkillSpec, SubagentRef

    async def delegate(*args, **kwargs):
        raise AssertionError("Prompt composition did not delegate")

    seen = []

    async def provider(messages, info):
        seen.extend(info.model_request_parameters.instruction_parts or ())
        assert {"list_skills", "load_skill", "list_subagents", "delegate_task"} <= {
            tool.name for tool in info.function_tools
        }
        return ModelResponse(parts=[TextPart("done")])

    skill = SkillDefinition(SkillSpec("guide", "GUIDE BODY"))
    listed = SkillCapability((skill,), SkillSourceRegistry(), preload_skills=(skill,))
    delegates = SubagentCapability((SubagentRef("agent", "reviewer"),), delegate, {"reviewer": "Review."})
    prompt = ToolPrompt()
    for capability in (listed, delegates):
        prompt.collect(capability)
    capabilities = [listed, delegates, ToolPromptCapability(prompt)]
    assert any("Available skills" in str(part) for part in listed.get_instructions() or ())
    assert "Available subagents" in str(delegates.get_instructions())
    assert (await Agent(FunctionModel(provider), capabilities=capabilities)
            .run("go")).output == "done"
    guide, = [part.content for part in seen if "## Tool usage" in part.content]
    assert "Available skills" in guide and "Available subagents" in guide and "GUIDE BODY" not in guide
    preload, = [part.content for part in seen if part.content.startswith("[Begin preload skill: guide]")]
    assert preload.endswith("[End preload skill: guide]") and "GUIDE BODY" in preload


def test_exported_capabilities_share_base_without_copying_lifecycle_owners():
    from linktools.ai import capability

    leaves = (
        "AssetCapability", "FileSystemCapability", "MemoryCapability",
        "ProviderMessagesCapability", "PydanticToolControlCapability", "ReferencedInputsCapability",
        "SessionCapability", "ShellCapability", "SkillCapability", "SubagentCapability",
        "ToolResponsesCapability", "ToolResultsCapability", "TraceCapability",
    )
    assert all(issubclass(getattr(capability, name), BaseCapability) for name in leaves)
    native = BaseCapability()
    prompt = ToolPrompt()
    prompt.collect(native)
    assert not prompt.has_contributions and prompt.render() is None
