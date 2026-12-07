#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Render the model-facing guide from registered capability descriptions."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolUsage:
    """One capability section. Tools use registered names; entries use callable IDs."""

    title: str
    description: str = ""
    tools: Mapping[str, str] = field(default_factory=dict)
    entries: Mapping[str, str] = field(default_factory=dict)


@runtime_checkable
class _ToolUsageProvider(Protocol):
    def get_tool_usage(self) -> ToolUsage | None: ...


@dataclass(slots=True)
class ToolPrompt:
    """Combine the sections for one Agent without changing any capability."""

    has_contributions: bool = field(default=False, init=False)
    _sections: list[str] = field(default_factory=list, init=False)

    def collect(self, capability: object, *, available: Set[str] | None = None) -> None:
        """Collect a section, filtering against the host's selection when supplied."""
        if not isinstance(capability, _ToolUsageProvider) or (usage := capability.get_tool_usage()) is None:
            return
        self.has_contributions = True
        tools = [
            f"- `{name}`: {note}"
            for name, value in sorted(usage.tools.items())
            if (available is None or name in available) and (note := value.strip())
        ]
        if not tools:
            return
        parts = [f"### {usage.title}"]
        if description := usage.description.strip():
            parts.append(description)
        if usage.entries:
            parts.append("\n".join(
                f"- `{id}`: {value}" if value else f"- `{id}`"
                for id, value in sorted(usage.entries.items())
            ))
        parts.append("**Tools**\n" + "\n".join(tools))
        self._sections.append("\n\n".join(parts))

    def render(self) -> str | None:
        return "\n\n".join(("## Tool usage", *self._sections)) if self._sections else None


__all__ = ["ToolPrompt", "ToolUsage"]
