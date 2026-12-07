"""Combine tool directories and usage notes before an Agent's prompt is built."""

from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import Protocol, Self, TypeVar, runtime_checkable

_CapabilityT = TypeVar("_CapabilityT")


@runtime_checkable
class ToolUsage(Protocol):
    """Optional capability method for usage notes on its registered tools."""

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return `tool_id -> usage note`, without restating tool schemas."""
        ...


@runtime_checkable
class _ToolPromptSource(Protocol):
    def _with_tool_prompt(self, prompt: "ToolPrompt", available: Set[str] | None = None) -> Self: ...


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

    def add_tool_usage(self, usage: Mapping[str, str], *, available: Set[str] | None = None) -> None:
        """Render the given tool notes, filtered only by an explicit host selection."""
        for name, note in sorted(usage.items()):
            if (available is None or name in available) and (note := note.strip()):
                self.add(usage=f"- `{name}`: {note}")

    def collect_tool_usage(self, capability: _CapabilityT, available: Set[str]) -> _CapabilityT:
        """Use a selected capability's notes instead of its standalone block."""
        if isinstance(capability, _ToolPromptSource):
            return capability._with_tool_prompt(self, available)
        if available and isinstance(capability, ToolUsage):
            self.add_tool_usage(capability.get_tool_usage(), available=available)
        return capability

    def compose(self, capabilities: Sequence[_CapabilityT]) -> list[_CapabilityT]:
        """Collect known guides and keep the original capability instances reusable."""
        return [
            item._with_tool_prompt(self) if isinstance(item, _ToolPromptSource) else item
            for item in capabilities
        ]

    def render(self) -> str | None:
        parts = list(self._directories)
        if self._usage:
            parts.append("## How to call\n" + "\n".join(self._usage))
        return "\n\n".join(parts) if parts else None


__all__ = ["ToolPrompt", "ToolUsage"]
