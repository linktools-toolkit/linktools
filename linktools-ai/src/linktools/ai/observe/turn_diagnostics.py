#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Opt-in timings for canonical turn boundaries."""

import os
import sys
from asyncio import CancelledError
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic_ns, process_time_ns

from linktools.core import environ

from ..errors import AIError, current_error_log_id

_logger = environ.get_logger("ai.turn")
_enabled = ContextVar("ai_turn_phase_logging", default=False)
_Fields = dict[str, int | float | bool | None]


@contextmanager
def turn_log_scope(enabled: bool) -> Iterator[None]:
    """Apply one Runtime's logging policy to this request and its child tasks."""
    token = _enabled.set(enabled)
    try:
        yield
    finally:
        _enabled.reset(token)


def _rss_kib() -> int | None:
    if sys.platform != "linux":
        return None
    try:
        with open("/proc/self/statm", encoding="ascii") as stream:
            return int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024
    except (OSError, ValueError, IndexError):
        return None


def _emit(phase: str, *, turn_id: str | None, generation: int | None, status: str,
          error_code: str | None = None, fields: _Fields) -> None:
    _logger.info(
        "Turn phase: phase=%s status=%s turn_id=%r generation=%s correlation_id=%s pid=%s error_code=%s %s",
        phase, status, turn_id, generation, current_error_log_id(), os.getpid(), error_code,
        " ".join(f"{name}={value}" for name, value in fields.items()),
    )


def log_turn_event(phase: str, *, turn_id: str, generation: int | None, status: str,
                   error_code: str | None = None, **fields: int | float | bool | None) -> None:
    """Log an existing lifecycle event without copying its payload."""
    if _enabled.get():
        _emit(phase, turn_id=turn_id, generation=generation, status=status, error_code=error_code, fields=fields)


@contextmanager
def turn_phase(phase: str, *, turn_id: str | None = None,
               generation: int | None = None, **fields: int | float | bool | None) -> Iterator[_Fields | None]:
    """Measure a boundary; RSS and CPU are process-wide, not per-turn attribution."""
    if not _enabled.get():
        yield None
        return

    _emit(phase, turn_id=turn_id, generation=generation, status="started", fields=fields)
    wall_start, cpu_start = monotonic_ns(), process_time_ns()
    status, code = "completed", None
    try:
        yield fields
    except BaseException as error:
        status = "cancelled" if isinstance(error, CancelledError) else "failed"
        code = error.code.value if isinstance(error, AIError) else type(error).__name__
        raise
    finally:
        fields["elapsed_ms"] = round((monotonic_ns() - wall_start) / 1_000_000, 3)
        fields["process_cpu_ms"] = round((process_time_ns() - cpu_start) / 1_000_000, 3)
        fields["rss_kib"] = _rss_kib()
        _emit(phase, turn_id=turn_id, generation=generation, status=status, error_code=code, fields=fields)


__all__ = ["log_turn_event", "turn_log_scope", "turn_phase"]
