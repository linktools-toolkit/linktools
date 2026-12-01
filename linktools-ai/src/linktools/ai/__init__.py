#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public LinkTools AI composition and runtime API."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .capability import AgentContext
    from .runtime import Agent, Runtime, RuntimeFeatures, Session
    from .execution import Execution
    from .workspace import Workspace

__all__ = [
    "Agent",
    "RuntimeFeatures",
    "Execution",
    "AgentContext",
    "Runtime",
    "Session",
    "Workspace",
]


def __getattr__(name: str) -> object:
    """Keep domain imports independent until a root export is requested."""
    if name in {"Agent", "Runtime", "RuntimeFeatures", "Session"}:
        import linktools.ai.runtime as runtime

        globals()[name] = getattr(runtime, name)
    elif name == "Execution":
        from .execution import Execution

        globals()[name] = Execution
    elif name == "AgentContext":
        from .capability import AgentContext

        globals()[name] = AgentContext
    elif name == "Workspace":
        from .workspace import Workspace

        globals()[name] = Workspace
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return globals()[name]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
