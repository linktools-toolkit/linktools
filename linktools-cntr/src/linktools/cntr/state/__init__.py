#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Container state: installed set + running set."""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "InstalledStateStore": "._installed",
    "RunningStateStore": ".running",
    "RuntimeStateUnavailable": ".running",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
