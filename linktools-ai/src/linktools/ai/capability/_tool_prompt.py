"""Combine tool directories and usage notes before an Agent's prompt is built."""

from collections.abc import Mapping, Sequence, Set
from copy import copy
from dataclasses import dataclass, field
from typing import Protocol, TypeVar, runtime_checkable

_CapabilityT = TypeVar("_CapabilityT")


@runtime_checkable
class ToolUsage(Protocol):
    """Optional capability method for usage notes on its registered tools."""

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return `tool_id -> usage note`, without restating tool schemas."""
        ...


@dataclass(slots=True)
class ToolPrompt:
    """One Agent's shared tool guides; scan registered capabilities, not prompt text."""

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
        if available is None and directory is not None:
            self.add(directory=directory[0], usage=directory[1])
        for name, note in sorted(usage.items()):
            if (available is None or name in available) and (note := note.strip()):
                self.add(usage=f"- `{name}`: {note}")

    def bind(self, capability: _CapabilityT, *, available: Set[str] | None = None) -> _CapabilityT:
        """Collect one capability's guidance; no selection means no filter."""
        if not isinstance(capability, ToolUsage):
            return capability
        # Keep plain prompt rendering independent of the native capability stack.
        from ._base import BaseCapability

        usage = capability.get_tool_usage()
        if isinstance(capability, BaseCapability):
            directory = capability._tool_directory()
            if directory is not None or usage:
                self.add_tool_usage(usage, available=available, directory=directory)
                bound = copy(capability)
                bound._tool_prompt_collected = True
                return bound
        elif usage:
            self.add_tool_usage(usage, available=available)
        return capability

    def compose(self, capabilities: Sequence[_CapabilityT]) -> list[_CapabilityT]:
        """Bind each capability once, leaving the originals reusable."""
        return [self.bind(item) for item in capabilities]

    def render(self) -> str | None:
        parts = list(self._directories)
        if self._usage:
            parts.append("## How to call\n" + "\n".join(self._usage))
        return "\n\n".join(parts) if parts else None


__all__ = ["ToolPrompt", "ToolUsage"]
