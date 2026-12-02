#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Built-in application defaults, using the RuntimeFeatures namespace layout."""

from typing import Final

DEFAULTS: Final = {
    "agent": {
        "tool_retries": 3,
        "output_retries": 3,
    },
    "execution": {
        "auto_recover": False,
        "checkpoints": False,
        "retain_history": False,
    },
    "session": {
        "phase_logging": False,
    },
    "stream": {
        "close_timeout_seconds": 5.0,
        "output_preview_field": None,
    },
    "task": {
        "model_refresh_interval_seconds": 1.0,
        "stream_reconnect_attempts": 0,
    },
}

__all__ = ["DEFAULTS"]
