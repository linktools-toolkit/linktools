#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent runtime composition, lifecycle, and domain entry points."""

from typing import TYPE_CHECKING

from linktools.lazy import lazy_exports as _lazy_exports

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

__getattr__, __dir__ = _lazy_exports(globals(), _EXPORT_MODULES)
