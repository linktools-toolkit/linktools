#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable Agent, Skill, and MCP declaration contracts."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._adapter import AgentSpecAdapter, MCPServerSpecAdapter, RuleInstructionAdapter, SkillSpecAdapter
from ._codec import AgentSpecCodec, MCPServerSpecCodec, SkillSpecCodec, SpecCodec
from ._contract import (
    DEFAULT_AGENT_RETRIES,
    AgentSpec,
    AgentUsageLimits,
    MCPServerSpec,
    SkillSpec,
    SubagentRef,
    ThinkingEffort,
    ThinkingValue,
    canonical_selectors,
    normalize_thinking,
    mcp_server_selector,
    mcp_tool_selector,
    parse_mcp_tool_selector,
)
from ..core import validate_logical_id
from ._instructions import (
    RuleInstructionResolver,
    DEFAULT_REPOSITORY_INSTRUCTION_BYTES,
    DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS,
    RepositoryInstructionDocument,
    RepositoryInstructionResolver,
    RepositoryInstructions,
)
from ._identity import (
    CapabilityRef,
    agent_ref_payload,
    binding_digest_payload,
    capability_ref_payload,
)
from ._naming import mcp_server_name_token

if TYPE_CHECKING:
    from ._schema import canonicalize_json_schema, canonicalize_pydantic_model_schema

__all__ = [
    "DEFAULT_AGENT_RETRIES",
    "CapabilityRef",
    "AgentSpec",
    "AgentSpecCodec",
    "AgentSpecAdapter",
    "AgentUsageLimits",
    "RuleInstructionAdapter",
    "RuleInstructionResolver",
    "DEFAULT_REPOSITORY_INSTRUCTION_BYTES",
    "DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS",
    "agent_ref_payload",
    "binding_digest_payload",
    "canonicalize_json_schema",
    "canonicalize_pydantic_model_schema",
    "validate_logical_id",
    "capability_ref_payload",
    "MCPServerSpec",
    "MCPServerSpecAdapter",
    "MCPServerSpecCodec",
    "RepositoryInstructionDocument",
    "RepositoryInstructionResolver",
    "RepositoryInstructions",
    "SkillSpecAdapter",
    "SkillSpec",
    "SkillSpecCodec",
    "SubagentRef",
    "SpecCodec",
    "ThinkingEffort",
    "ThinkingValue",
    "canonical_selectors",
    "normalize_thinking",
    "mcp_server_name_token",
    "mcp_server_selector",
    "mcp_tool_selector",
    "parse_mcp_tool_selector",
]


_SCHEMA_EXPORTS = ("canonicalize_json_schema", "canonicalize_pydantic_model_schema")

for _export in _SCHEMA_EXPORTS:
    globals().pop(_export, None)
del _export


def __getattr__(name: str) -> object:
    if name not in _SCHEMA_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("._schema", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
