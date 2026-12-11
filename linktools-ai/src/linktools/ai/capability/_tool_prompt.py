#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Render the model-facing guide from registered capability descriptions."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolUsage:
    """One capability section. Lower orders come first; ties keep registration order."""

    title: str
    description: str = ""
    tools: Mapping[str, str] = field(default_factory=dict)
    order: int = 0


@runtime_checkable
class _ToolUsageProvider(Protocol):
    def get_tool_usage(self) -> ToolUsage | None: ...


@dataclass(slots=True)
class ToolPrompt:
    """Combine the sections for one Agent without changing any capability."""

    has_contributions: bool = field(default=False, init=False)
    _sections: list[tuple[int, str]] = field(default_factory=list, init=False)

    def collect(self, capability: object, *, available: Set[str] | None = None) -> None:
        """Collect a section, filtering against the host's selection when supplied."""
        if not isinstance(capability, _ToolUsageProvider) or (usage := capability.get_tool_usage()) is None:
            return
        self.has_contributions = True
        tools = [
            f"- `{name}`: {note}"
            for name, value in usage.tools.items()
            if (available is None or name in available) and (note := value.strip())
        ]
        if not tools:
            return
        parts = [f"### {usage.title}"]
        if description := usage.description.strip():
            parts.append(description)
        parts.append("**Tools**\n" + "\n".join(tools))
        self._sections.append((usage.order, "\n\n".join(parts)))

    def render(self) -> str | None:
        if not self._sections:
            return None
        sections = sorted(self._sections, key=lambda section: section[0])
        return "\n\n".join(("## Tool usage", *(text for _, text in sections)))


__all__ = ["ToolPrompt", "ToolUsage"]
