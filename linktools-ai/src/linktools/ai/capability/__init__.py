#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public capability extension contracts."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

from ._context import AgentContext
from ._services import AgentServices, ServiceKey
from ._tool_signal import ToolCallFailed, ToolCallRetry
from ._tool_prompt import ToolPrompt, ToolUsage
from ._tool_metadata import (
    ToolClass,
    ToolEffectPolicy,
    is_tool_class,
    is_tool_effect_policy,
    TOOL_CLASS_METADATA_KEY,
    TOOL_MCP_SELECTOR_METADATA_KEY,
    TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY,
    TOOL_CONTEXT_DEDUPE_METADATA_KEY,
    TOOL_EFFECT_POLICY_METADATA_KEY,
    TOOL_PATH_FIELDS_METADATA_KEY,
    TOOL_PLAN_SAFE_METADATA_KEY,
    tool_class_from_metadata,
    durable_tool_metadata,
    tool_argument_preview_field,
    tool_compaction_keep_result_from_metadata,
    tool_context_dedupe_from_metadata,
    tool_effect_policy_from_metadata,
    tool_path_fields_from_metadata,
    tool_plan_safe_from_metadata,
    tool_metadata,
    validate_tool_metadata,
)

if TYPE_CHECKING:
    from ._base import BaseCapability, ToolPromptCapability
    from ._persistence import TRACE_RUNS, TraceCapability, TraceRun
    from ._tool_responses import ToolResponseFixture, ToolResponsesCapability
    from ._tool_results import ToolResultsCapability
    from ._agent_result import AgentResultCapability, AgentResultContext
    from ._run_callbacks import RunCallbacks, RunCallbackScope, bind_run_callbacks
    from ._referenced_inputs import MCPInputResolver, ReferencedInputResult, ReferencedInputsCapability
    from ._provider_messages import ProviderMessagesCapability
    from ._agent_call import AgentCallCapability
    from ._asset import AssetCapability
    from ._tool_identity import ToolCallIdentity
    from ._declaration import AgentDeclarationLoader, capture_contributions
    from ._resource_path import (
        mcp_resource_path,
        validate_resource_path,
        validate_resource_tree,
    )
    from ._contribution import CapabilityContribution
    from ._loading import CapabilityLoadContext, CapabilityLoadEntry, CapabilityLoader
    from ._skill import SkillCapability
    from ._skill_source import (
        SkillDefinition,
        AssetSkillSource,
        SkillLocation,
        SkillSource,
        SkillResource,
        SkillInput,
        SkillReadReceipt,
        SKILL_READ_METADATA_KEY,
        PRELOAD_SKILL_READS_METADATA_KEY,
        SkillSourceView,
        SkillSourceRef,
        SkillSourceRegistry,
    )
    from ._subagent import SUBAGENT_CAPABILITY_ID, SubagentCapability, SubagentDelegate
    from ._pydantic_tool_control import PydanticToolControlCapability
    from ._shell import COMMAND_JOBS, ShellCapability
    from ._filesystem import (
        FILE_TOOLS,
        FileSystemCapability,
        FileSystemToolDeclaration,
        filesystem_capabilities,
        filesystem_tool_declarations,
    )
    from ..spec import mcp_server_selector, mcp_tool_selector
    from ._memory import MEMORY_STORE, MemoryCapability
    from ._session import SessionCapability

__all__ = [
    "AgentCallCapability",
    "BaseCapability",
    "ToolPromptCapability",
    "MCPInputResolver", "ReferencedInputResult", "ReferencedInputsCapability", "ProviderMessagesCapability",
    "SessionCapability",
    "MemoryCapability",
    "ToolResponseFixture",
    "TraceCapability",
    "TraceRun",
    "ToolResponsesCapability",
    "ToolResultsCapability",
    "AgentResultCapability", "AgentResultContext",
    "RunCallbacks", "RunCallbackScope", "bind_run_callbacks",
    "AssetCapability",
    "FileSystemCapability",
    "ShellCapability",
    "ToolClass",
    "ToolEffectPolicy",
    "ToolPrompt",
    "ToolUsage",
    "is_tool_class",
    "is_tool_effect_policy",
    "AgentContext",
    "AgentServices",
    "ServiceKey",
    "FILE_TOOLS",
    "COMMAND_JOBS",
    "MEMORY_STORE",
    "TRACE_RUNS",
    "ToolCallIdentity",
    "AgentDeclarationLoader",
    "capture_contributions",
    "CapabilityContribution",
    "CapabilityLoadContext",
    "CapabilityLoadEntry",
    "CapabilityLoader",
    "AssetSkillSource",
    "SkillCapability",
    "SubagentCapability",
    "TOOL_CLASS_METADATA_KEY",
    "TOOL_MCP_SELECTOR_METADATA_KEY",
    "TOOL_COMPACTION_KEEP_RESULT_METADATA_KEY",
    "TOOL_CONTEXT_DEDUPE_METADATA_KEY",
    "TOOL_EFFECT_POLICY_METADATA_KEY",
    "TOOL_PATH_FIELDS_METADATA_KEY",
    "TOOL_PLAN_SAFE_METADATA_KEY",
    "FileSystemToolDeclaration",
    "SkillDefinition",
    "SkillLocation",
    "SkillSource",
    "SkillResource",
    "SkillInput",
    "SkillReadReceipt",
    "SKILL_READ_METADATA_KEY",
    "PRELOAD_SKILL_READS_METADATA_KEY",
    "SkillSourceView",
    "SkillSourceRef",
    "SkillSourceRegistry",
    "SubagentDelegate",
    "ToolCallFailed",
    "ToolCallRetry",
    "PydanticToolControlCapability",
    "mcp_resource_path",
    "mcp_server_selector",
    "mcp_tool_selector",
    "filesystem_capabilities",
    "filesystem_tool_declarations",
    "validate_resource_path",
    "validate_resource_tree",
    "tool_class_from_metadata",
    "durable_tool_metadata",
    "tool_argument_preview_field",
    "tool_compaction_keep_result_from_metadata",
    "tool_context_dedupe_from_metadata",
    "tool_effect_policy_from_metadata",
    "tool_path_fields_from_metadata",
    "tool_plan_safe_from_metadata",
    "tool_metadata",
    "validate_tool_metadata",
]

_EXPORT_MODULES = {
    "FILE_TOOLS": "._filesystem",
    "COMMAND_JOBS": "._shell",
    "MEMORY_STORE": "._memory",
    "TRACE_RUNS": "._persistence",
    "BaseCapability": "._base",
    "ToolPromptCapability": "._base",
    "TraceCapability": "._persistence",
    "TraceRun": "._persistence",
    "ToolResponseFixture": "._tool_responses",
    "ToolResponsesCapability": "._tool_responses",
    "ToolResultsCapability": "._tool_results",
    "AgentResultCapability": "._agent_result",
    "AgentResultContext": "._agent_result",
    "RunCallbacks": "._run_callbacks",
    "RunCallbackScope": "._run_callbacks",
    "bind_run_callbacks": "._run_callbacks",
    "MCPInputResolver": "._referenced_inputs",
    "ReferencedInputResult": "._referenced_inputs",
    "ReferencedInputsCapability": "._referenced_inputs",
    "AgentCallCapability": "._agent_call",
    "ProviderMessagesCapability": "._provider_messages",
    "AssetCapability": "._asset",
    "ToolCallIdentity": "._tool_identity",
    "AgentDeclarationLoader": "._declaration",
    "capture_contributions": "._declaration",
    "mcp_resource_path": "._resource_path",
    "validate_resource_path": "._resource_path",
    "validate_resource_tree": "._resource_path",
    "CapabilityContribution": "._contribution",
    "CapabilityLoadContext": "._loading",
    "CapabilityLoadEntry": "._loading",
    "CapabilityLoader": "._loading",
    "SkillCapability": "._skill",
    "SkillDefinition": "._skill_source",
    "AssetSkillSource": "._skill_source",
    "SkillLocation": "._skill_source",
    "SkillSource": "._skill_source",
    "SkillResource": "._skill_source",
    "SkillInput": "._skill_source",
    "SkillReadReceipt": "._skill_source",
    "SKILL_READ_METADATA_KEY": "._skill_source",
    "PRELOAD_SKILL_READS_METADATA_KEY": "._skill_source",
    "SkillSourceView": "._skill_source",
    "SkillSourceRef": "._skill_source",
    "SkillSourceRegistry": "._skill_source",
    "SubagentCapability": "._subagent",
    "SubagentDelegate": "._subagent",
    "PydanticToolControlCapability": "._pydantic_tool_control",
    "ShellCapability": "._shell",
    "FileSystemCapability": "._filesystem",
    "FileSystemToolDeclaration": "._filesystem",
    "filesystem_capabilities": "._filesystem",
    "filesystem_tool_declarations": "._filesystem",
    "mcp_server_selector": "..spec",
    "mcp_tool_selector": "..spec",
    "MemoryCapability": "._memory",
    "SessionCapability": "._session",
}

# reload preserves the module dictionary, including cached exports.

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
