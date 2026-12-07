"""Combine tool directories and usage notes before an Agent's prompt is built."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, Self, TypeVar, runtime_checkable

from pydantic_ai.capabilities import AbstractCapability

_CapabilityT = TypeVar("_CapabilityT", bound=AbstractCapability[Any])


@runtime_checkable
class ToolUsage(Protocol):
    """Optional capability method for usage notes on its registered tools."""

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return `tool_id -> usage note`, without restating tool schemas."""
        ...


@runtime_checkable
class _ToolPromptSource(Protocol):
    def _with_tool_prompt(self, prompt: "ToolPrompt") -> Self: ...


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
