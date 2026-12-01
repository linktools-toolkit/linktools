#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Container lifecycle dispatch."""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "LifecycleDispatcher": ".dispatcher",
    "LifecycleStep": ".dispatcher",
    "Hook": ".hooks",
    "HookPhase": ".hooks",
    "HookRegistry": ".hooks",
    "HookError": ".hooks",
    "HookValidationError": ".hooks",
    "HookOrderError": ".hooks",
    "HookCycleError": ".hooks",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
