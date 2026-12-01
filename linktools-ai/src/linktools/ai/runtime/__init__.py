#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent runtime composition, lifecycle, and domain entry points."""

from importlib import import_module
from typing import TYPE_CHECKING

from ._turn_notices import TurnNotice, TurnNoticeScope, TurnNoticeTransport

if TYPE_CHECKING:
    from ._agent import Agent, Session
    from ._composition_domains import RuntimeTasks, RuntimeEvaluations
    from ._domains import RuntimeAgents, RuntimeExecutions, RuntimeMetrics, RuntimeSessions
    from ._features import RuntimeFeatures, RuntimeFeaturesSource, RuntimeFeaturesResolution
    from ._runtime_service import Runtime, RuntimeStatus
    from ..observe import RuntimeMetricsStatus, RuntimeMetricsFlushResult

__all__ = [
    "Agent",
    "Session",
    "Runtime",
    "RuntimeStatus",
    "RuntimeFeatures",
    "RuntimeFeaturesSource", "RuntimeFeaturesResolution",
    "RuntimeAgents",
    "RuntimeExecutions",
    "RuntimeMetrics",
    "RuntimeTasks",
    "RuntimeEvaluations",
    "RuntimeMetricsStatus",
    "RuntimeMetricsFlushResult",
    "RuntimeSessions",
    "TurnNotice", "TurnNoticeScope", "TurnNoticeTransport",
]

_EXPORT_MODULES = {
    "Agent": "._agent",
    "Session": "._agent",
    "Runtime": "._runtime_service",
    "RuntimeStatus": "._runtime_service",
    "RuntimeFeatures": "._features",
    "RuntimeFeaturesSource": "._features",
    "RuntimeFeaturesResolution": "._features",
    "RuntimeAgents": "._domains",
    "RuntimeExecutions": "._domains",
    "RuntimeMetrics": "._domains",
    "RuntimeTasks": "._composition_domains",
    "RuntimeEvaluations": "._composition_domains",
    "RuntimeMetricsStatus": "..observe",
    "RuntimeMetricsFlushResult": "..observe",
    "RuntimeSessions": "._domains",
}

# reload preserves the module dictionary, including cached exports.
for _export in _EXPORT_MODULES:
    globals().pop(_export, None)
del _export


def __getattr__(name: str) -> object:
    """Load the owning implementation only when its public export is used."""
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
