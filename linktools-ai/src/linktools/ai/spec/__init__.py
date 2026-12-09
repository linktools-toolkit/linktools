#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Durable Agent, Skill, and MCP declaration contracts."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

from ._adapter import AgentSpecAdapter, MCPServerSpecAdapter, RuleInstructionAdapter, SkillSpecAdapter
from ._codec import AgentSpecCodec, MCPServerSpecCodec, SkillSpecCodec, SpecCodec
from ._contract import (
    DEFAULT_AGENT_RETRIES,
    AgentRecordRef,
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
from ..core import DEFAULT_REPOSITORY_INSTRUCTION_BYTES, DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS, validate_logical_id
from ._instructions import (
    RuleInstructionResolver,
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
from ._naming import mcp_model_tool_identity, mcp_model_tool_name, mcp_server_name_token

if TYPE_CHECKING:
    from ._schema import canonicalize_json_schema, canonicalize_pydantic_model_schema

__all__ = [
    "DEFAULT_AGENT_RETRIES",
    "CapabilityRef",
    "AgentRecordRef",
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
    "mcp_model_tool_identity",
    "mcp_model_tool_name",
    "mcp_server_name_token",
    "mcp_server_selector",
    "mcp_tool_selector",
    "parse_mcp_tool_selector",
]


_EXPORT_MODULES = {
    "canonicalize_json_schema": "._schema",
    "canonicalize_pydantic_model_schema": "._schema",
}

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
