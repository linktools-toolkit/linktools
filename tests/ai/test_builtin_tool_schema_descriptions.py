#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Built-in function tools explain their model-facing input properties."""

import pytest

from linktools.ai.capability import (
    MemoryCapability, ShellCapability, SkillCapability, SkillSourceRegistry, SubagentCapability,
)
from linktools.ai.capability._filesystem import _FileSystemToolset
from linktools.ai.capability.planning import HarnessPlanning
from linktools.ai.core import PromptLimits
from linktools.ai.spec import SubagentRef
from linktools.ai.workspace import WorkspacePolicy


async def _unused_delegate(*args: object, **kwargs: object) -> None:
    pytest.fail("schema inspection must not invoke the subagent")


def test_builtin_tool_schemas_describe_each_parameter():
    preview = _FileSystemToolset(
        ("read_file", "list_files"), None, WorkspacePolicy(), PromptLimits(), bounded_previews=True,
    )
    subagents = SubagentCapability((SubagentRef("agent", "child"),), _unused_delegate, allow_files=True).get_toolset()
    skills = SkillCapability((), SkillSourceRegistry()).get_toolset()
    planning = HarnessPlanning.for_store_resolver(lambda _: pytest.fail("schema inspection must not open the plan store"))
    definitions = (
        *preview.tools.values(),
        *subagents.tools.values(),
        *skills.tools.values(),
        *MemoryCapability().tool_definitions(),
        *ShellCapability().tool_definitions(),
        *planning.get_toolset().tools.values(),
    )
    for tool in definitions:
        schema = tool.tool_def.parameters_json_schema
        for name, field in schema.get("properties", {}).items():
            assert field.get("description"), f"{tool.name}.{name}"

    delegation = subagents.tools["delegate_task"].tool_def.parameters_json_schema
    assert set(delegation["required"]) == {"id", "task"}
    assert set(delegation["properties"]) == {"id", "task", "files"}
    assert "instead of pasting" in delegation["properties"]["task"]["description"]
    assert delegation["properties"]["files"]["default"] == []
