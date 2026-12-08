#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime-scoped memory tools over a host-owned store."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from pydantic_ai import Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset, FilteredToolset, FunctionToolset
from pydantic_ai_harness.memory import Memory, MemoryStore

from ..core import validate_memory_scope
from ..errors import AIError, ErrorCode
from ._base import BaseCapability
from ._context import AgentContext
from ._services import ServiceKey
from ._tool_metadata import _registered_preview, tool_metadata
from ._tool_signal import ToolCallRetry


_MEMORY_TOOLS: dict[str, tuple[Mapping[str, object], str | None]] = {
    "delete_memory": (tool_metadata(tool_class="memory", effect_policy="replay_safe", compaction_keep_result=True), "file"),
    "read_memory": (tool_metadata(tool_class="memory", effect_policy="none", plan_safe=True, compaction_keep_result=True), "file"),
    "search_memory": (tool_metadata(tool_class="memory", effect_policy="none", plan_safe=True, compaction_keep_result=True), None),
    "write_memory": (tool_metadata(tool_class="memory", effect_policy="replay_safe", compaction_keep_result=True), "file"),
}

MEMORY_STORE: ServiceKey[MemoryStore] = ServiceKey("memory_store")


class MemoryCapability(BaseCapability[AgentContext[object]]):
    """Expose memory tools using the scope captured by the owning Runtime.

    The host selects storage; admitted executions retain their original scope.
    Imported input contexts use isolated captured memory. Omitting this
    declaration disables memory for ordinary new executions.
    """

    id = "runtime.memory"

    def __init__(self, *, scope: str = "default") -> None:
        self._scope = validate_memory_scope(scope)

    @property
    def scope(self) -> str:
        return self._scope

    def tool_definitions(self) -> tuple[Tool[Any], ...]:
        """Declare the same native tools that are bound for each execution."""
        return _memory(tuple(_MEMORY_TOOLS)).tool_definitions()

    @classmethod
    def select_tools(cls, names: Sequence[str]) -> tuple[str, ...]:
        """Select this capability's tools from an Agent selection."""
        return tuple(_MEMORY_TOOLS) if "*" in names else tuple(name for name in _MEMORY_TOOLS if name in names)

    def for_tools(self, selected_tool_names: Sequence[str]) -> AbstractCapability[AgentContext[object]]:
        """Expose the selected memory tools using the store in the invocation context."""
        selected = frozenset(selected_tool_names)
        if selected.difference(_MEMORY_TOOLS):
            raise ValueError("unknown memory tools")
        return _memory(tuple(name for name in _MEMORY_TOOLS if name in selected))

    def for_agent(self, agent: object) -> "MemoryCapability":
        raise AIError(ErrorCode.CAPABILITY_RESOLUTION_INVALID,
                      safe_details={"reason": "memory_declaration_requires_host"})


def _resolve_store(ctx: RunContext[AgentContext[object]]) -> MemoryStore:
    return MemoryCapability.require_service(
        ctx, MEMORY_STORE, safe_details={"phase": "memory_toolset", "reason": "memory_store_missing"},
    )


def _validate_memory_content(ctx: RunContext[AgentContext[object]], content: str, **_kwargs: object) -> None:
    """Reject unsupported model-authored text before accessing storage."""
    del ctx
    if "\x00" in content:
        raise ToolCallRetry("content: NUL characters are not allowed. Remove them and retry.")
    try:
        content.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise ToolCallRetry("content: Invalid UTF-8 text. Replace invalid Unicode characters and retry.") from None


@dataclass
class _SelectedMemory(Memory[AgentContext[object]]):
    selected_tool_names: tuple[str, ...] = ()

    def tool_definitions(self, *, bound: bool = False) -> tuple[Tool[Any], ...]:
        toolset = cast("FunctionToolset[AgentContext[object]]", super().get_toolset())
        for name, (metadata, preview_field) in _MEMORY_TOOLS.items():
            tool = toolset.tools[name]
            if name == "write_memory":
                tool.args_validator = _validate_memory_content
            tool.metadata = {**(tool.metadata or {}), **metadata}
            if bound and preview_field is not None:
                tool.metadata.update(_registered_preview(preview_field))
        return tuple(toolset.tools[name] for name in _MEMORY_TOOLS)

    def get_toolset(self) -> AbstractToolset[AgentContext[object]] | None:
        self.tool_definitions(bound=True)
        toolset = super().get_toolset()
        if toolset is None:
            return None
        selected = frozenset(self.selected_tool_names)
        return FilteredToolset(toolset, lambda _ctx, tool: tool.name in selected)


def _memory(selected: tuple[str, ...]) -> _SelectedMemory:
    guidance = "Use the available persistent-memory tools when durable notes are useful: "
    guidance += ", ".join(f"`{name}`" for name in selected) + "."
    return _SelectedMemory(store_resolver=_resolve_store, agent_name="memory", inject_memory=False,
                        guidance=guidance, selected_tool_names=selected, id="linktools.ai.memory")


__all__ = ["MEMORY_STORE", "MemoryCapability"]
