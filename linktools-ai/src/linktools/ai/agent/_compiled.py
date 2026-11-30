#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Immutable output-independent Agent semantics."""

from dataclasses import dataclass

from ..capability import CapabilityContribution, SkillDefinition, tool_class_from_metadata
from ..errors import AIError, ErrorCode
from ..model import ModelBinding
from ..spec import AgentSpec, MCPServerSpec


@dataclass(frozen=True, slots=True)
class CompiledAgent:
    spec: AgentSpec
    model: ModelBinding
    selected_tools: "tuple[CapabilityContribution[object], ...]"
    selected_skills: "tuple[CapabilityContribution[object], ...]"
    selected_mcp: "tuple[CapabilityContribution[object], ...]"
    selected_capabilities: "tuple[CapabilityContribution[object], ...]"
    selected_subagents: "tuple[str, ...]"
    tool_policy: "tuple[str, ...]"
    mcp_policy: "tuple[str, ...]"
    runtime_contributions: "tuple[CapabilityContribution[object], ...]" = ()
    retain_history: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.spec, AgentSpec):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
        groups = (
            ("tool", self.selected_tools),
            ("skill", self.selected_skills),
            ("mcp", self.selected_mcp),
            ("capability", self.selected_capabilities),
        )
        identities: set[tuple[str, str]] = set()
        for expected_kind, values in groups:
            previous: str | None = None
            for value in values:
                if value.kind != expected_kind:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
                if expected_kind != "capability" and previous is not None and value.id < previous:
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
                identity = (value.kind, value.id)
                if identity in identities:
                    raise AIError(ErrorCode.CAPABILITY_CONFLICT, safe_details={})
                identities.add(identity)
                previous = value.id
        tools = {item.id: item for item in self.selected_tools}
        owned: set[str] = set()
        for capability in self.selected_capabilities:
            for ref in capability.tool_members or ():
                tool = tools.get(ref.id)
                if (tool is None or tool.revision != ref.revision
                        or tool_class_from_metadata(tool.contract.get("metadata")) != "business"):
                    raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
                if ref.id in owned:
                    raise AIError(ErrorCode.CAPABILITY_CONFLICT, safe_details={})
                owned.add(ref.id)
        if any(item.scope != "runtime" for item in self.runtime_contributions):
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})
        if tuple(sorted(set(self.selected_subagents))) != self.selected_subagents:
            raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID, safe_details={})

    @property
    def skill_definitions(self) -> "tuple[SkillDefinition, ...]":
        return tuple(value.value for value in self.selected_skills)

    @property
    def mcp_servers(self) -> "tuple[MCPServerSpec, ...]":
        return tuple(value.value for value in self.selected_mcp)

    @property
    def static_tool_names(self) -> "tuple[str, ...]":
        return tuple(value.id for value in self.selected_tools)


__all__ = ["CompiledAgent"]
