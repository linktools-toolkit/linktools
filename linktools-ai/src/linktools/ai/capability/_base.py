#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Shared instructions for SDK capabilities; callers own tool selection."""

from collections.abc import Mapping, Set
from copy import copy
from typing import Self, TypeVar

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

    def bind_tool_prompt(self, prompt: ToolPrompt, *, available: Set[str] | None = None) -> Self:
        """Contribute to a shared prompt without changing this reusable capability."""
        directory = self._tool_directory()
        usage = self.get_tool_usage()
        if directory is None and not usage:
            return self
        prompt.add_tool_usage(usage, available=available, directory=directory)
        bound = copy(self)
        bound._tool_prompt_collected = True
        return bound

    def get_instructions(self) -> AgentInstructions[_DepsT]:
        if self._tool_prompt_collected:
            return None
        prompt = ToolPrompt()
        prompt.add_tool_usage(self.get_tool_usage(), directory=self._tool_directory())
        return prompt.render()


__all__ = ["BaseCapability"]
