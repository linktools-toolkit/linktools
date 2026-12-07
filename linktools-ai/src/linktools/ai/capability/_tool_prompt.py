#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Combine tool directories and usage notes before an Agent's prompt is built."""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@runtime_checkable
class ToolUsage(Protocol):
    """Optional capability method for usage notes on its registered tools."""

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return `tool_id -> usage note`, without restating tool schemas."""
        ...


@runtime_checkable
class _ToolUsageContributor(Protocol):
    def contribute_tool_usage(self, prompt: ToolPrompt, *, available: Set[str] | None = None) -> None: ...


@dataclass(slots=True)
class ToolPrompt:
    """One Agent's shared tool guides; scan registered capabilities, not prompt text."""

    has_contributions: bool = field(default=False, init=False)
    _directories: list[str] = field(default_factory=list, init=False)
    _usage: list[str] = field(default_factory=list, init=False)

    def add(self, *, directory: str | None = None, usage: str | None = None) -> None:
        if directory:
            self._directories.append(directory)
        if usage:
            self._usage.append(usage)

    def add_tool_usage(
        self, usage: Mapping[str, str], *, available: Set[str] | None = None,
        directory: tuple[str, str] | None = None,
    ) -> None:
        """Render tool notes and any directory, filtered only by a host selection."""
        if usage or directory is not None:
            self.has_contributions = True
        if available is None and directory is not None:
            self.add(directory=directory[0], usage=directory[1])
        for name, note in sorted(usage.items()):
            if (available is None or name in available) and (note := note.strip()):
                self.add(usage=f"- `{name}`: {note}")

    def collect(self, capability: object, *, available: Set[str] | None = None) -> None:
        """Collect prompt text without wrapping or mutating the capability."""
        if isinstance(capability, _ToolUsageContributor):
            capability.contribute_tool_usage(self, available=available)
        elif isinstance(capability, ToolUsage):
            self.add_tool_usage(capability.get_tool_usage(), available=available)

    def render(self) -> str | None:
        parts = list(self._directories)
        if self._usage:
            parts.append("## How to call\n" + "\n".join(self._usage))
        return "\n\n".join(parts) if parts else None


__all__ = ["ToolPrompt", "ToolUsage"]
