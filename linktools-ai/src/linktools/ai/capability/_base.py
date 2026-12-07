"""Shared instructions for SDK capabilities; callers own tool selection."""

from collections.abc import Mapping
from typing import TypeVar

from pydantic_ai.capabilities import AbstractCapability, AgentInstructions

from ._tool_prompt import ToolPrompt

_DepsT = TypeVar("_DepsT")


class BaseCapability(AbstractCapability[_DepsT]):
    """A native capability that can describe its tools on its own or in Runtime."""

    _tool_prompt_collected = False

    def get_tool_usage(self) -> Mapping[str, str]:
        """Return short notes keyed by the exact registered tool ID."""
        return {}

    def _tool_directory(self) -> tuple[str, str] | None:
        """Return the available directory and its usage note when this capability has one."""
        return None

    def get_instructions(self) -> AgentInstructions[_DepsT]:
        if self._tool_prompt_collected:
            return None
        prompt = ToolPrompt()
        prompt.add_tool_usage(self.get_tool_usage(), directory=self._tool_directory())
        return prompt.render()


__all__ = ["BaseCapability"]
