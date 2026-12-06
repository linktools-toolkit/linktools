#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Call-local readiness handoff for built-in execution tree observations."""

import asyncio
from dataclasses import dataclass
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._service_api import ExecutionView


class ExecutionTreeReady(asyncio.Event):
    def __init__(self, positions: Callable[[], Mapping[str, int]] | None = None) -> None:
        super().__init__()
        self.views: tuple[tuple["ExecutionView", int, int], ...] | None = None
        self.positions = positions
        self.sampled = asyncio.Event()
        self.snapshot: tuple[tuple["ExecutionView", int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class ExecutionDiscovered:
    """An authorized descendant became visible in this observation."""

    execution_id: str
    parent_execution_id: str
    agent_id: str | None
    parent_invocation_id: str
    depth: int
    cursor: str | None = None


class ExecutionTopologyReady(asyncio.Event):
    """Opt into non-durable topology notices on this tree observation."""
