#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public LinkTools AI composition and runtime API."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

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


_EXPORT_MODULES = {
    "Agent": ".runtime",
    "RuntimeFeatures": ".runtime",
    "Execution": ".execution",
    "AgentContext": ".capability",
    "Runtime": ".runtime",
    "Session": ".runtime",
    "Workspace": ".workspace",
}

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
