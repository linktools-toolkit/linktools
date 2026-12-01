#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integration declarations, URL references and the container consumer protocol."""

from linktools._lazy import lazy_exports as _lazy_exports


_EXPORTS = {
    "Integration": "._base",
    "Integrations": "._base",
    "Authelia": "._authelia",
    "Nginx": "._nginx",
    "ResolvedSite": "._nginx_site",
    "Flare": "._flare",
    "endpoint": "._endpoint",
    "load_config_url": "._urls",
    "load_nginx_url": "._urls",
    "load_port_url": "._urls",
}

__all__ = tuple(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
