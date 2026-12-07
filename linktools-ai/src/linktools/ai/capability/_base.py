"""Native capability with shared ordinary instructions and tool guidance."""

from collections.abc import Mapping, Sequence, Set
from copy import copy
from typing import Self, TypeVar, final

from pydantic_ai.capabilities import AgentInstructions, Capability

from ._tool_prompt import ToolPrompt

_DepsT = TypeVar("_DepsT")


class BaseCapability(Capability[_DepsT]):
    """Own a capability's instructions and usage notes alongside its tools."""

    _tool_prompt_collected = False

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return short notes keyed by the exact registered tool ID."""
        return {}

    def get_capability_instructions(self) -> AgentInstructions[_DepsT]:
        """Return ordinary instructions, independently of the tool guidance."""
        return super().get_instructions()

    def _add_tool_directory(self, prompt: ToolPrompt) -> None:
        """Built-in discovery capabilities may contribute an available directory."""

    @final
    def get_instructions(self) -> AgentInstructions[_DepsT]:
        instructions = self.get_capability_instructions()
        if self._tool_prompt_collected:
            return instructions
        prompt = ToolPrompt()
        self._add_tool_directory(prompt)
        prompt.add_tool_usage(self.get_tool_usage())
        if (guide := prompt.render()) is None:
            return instructions
        if instructions is None:
            return guide
        if isinstance(instructions, Sequence) and not isinstance(instructions, str):
            return (guide, *instructions)
        return (guide, instructions)

    def _with_tool_prompt(self, prompt: ToolPrompt, available: Set[str] | None = None) -> Self:
        if self._tool_prompt_collected:
            return self
        if available is None:
            self._add_tool_directory(prompt)
        if available is None or available:
            prompt.add_tool_usage(self.get_tool_usage(), available=available)
        bound = copy(self)
        bound._tool_prompt_collected = True
        return bound


__all__ = ["BaseCapability"]
