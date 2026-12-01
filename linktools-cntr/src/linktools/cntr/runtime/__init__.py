#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Docker Compose execution layer for linktools-cntr."""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "ComposeOptions": ".compose",
    "ComposeRunner": ".compose",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
