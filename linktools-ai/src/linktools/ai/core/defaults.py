#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Built-in SDK defaults; Runtime overrides apply only to Runtime-owned options."""

from typing import Final

DEFAULTS: Final = {
    "agent": {
        "tool_retries": 3,
        "output_retries": 3,
    },
    "execution": {
        "auto_recover": False,
        "checkpoints": False,
        "model_output_retries": 1,
        "retain_history": False,
    },
    "model_transport": {
        "max_retries": 2,
        "retry_delay": 1.0,
        "retry_max_delay": 60.0,
        "retry_backoff_factor": 2.0,
    },
    "session": {
        "phase_logging": False,
    },
    "subagent": {
        "files": False,
    },
    "stream": {
        "close_timeout_seconds": 5.0,
        "live_buffer_max_bytes": 1024 * 1024,
        "output_preview_field": None,
    },
    "trace": {
        "batch_size": 128,
        "flush_interval": 3.0,
    },
    "task": {
        "model_refresh_interval_seconds": 1.0,
        "stream_reconnect_attempts": 0,
    },
}

__all__ = ["DEFAULTS"]
