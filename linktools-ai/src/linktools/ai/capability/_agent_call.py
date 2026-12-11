#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent-selected preparation of caller input before admission."""

from collections.abc import Callable
from copy import deepcopy

from ..core import Principal
from ..model import CanonicalUserInput, UserPromptInput
from ._base import BaseCapability
from ._context import AgentContext


class AgentCallCapability(BaseCapability[AgentContext[object]]):
    """Prepare a fresh standalone Agent input, or reject it by raising.

    The callback is pure: concurrent fresh contenders can evaluate it before
    admission chooses an owner. Only the prepared input becomes model input;
    the caller's original input remains the idempotency identity.
    """

    def __init__(self, prepare: Callable[[Principal, str, CanonicalUserInput], UserPromptInput]) -> None:
        self._prepare = prepare

    def agent_call(self, principal: Principal, agent_id: str, prompt: CanonicalUserInput) -> UserPromptInput:
        """Run the host's preparation without sharing mutable prompt parts."""
        return self._prepare(principal, agent_id, deepcopy(prompt))
