#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-memory timing for a single deadline-bound graph cancellation."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic


__all__ = ["TaskCancelProgress"]


class TaskCancelProgress:
    def __init__(self, graph_id: str) -> None:
        self.graph_id = graph_id
        self.started = self.step_started = monotonic()
        self.step = "activation"
        self.node_id: str | None = None
        self.stages: dict[str, float] = {}

    @contextmanager
    def track(self) -> Iterator[None]:
        token = _cancel_progress.set(self)
        try:
            yield
        finally:
            _cancel_progress.reset(token)

    def enter(self, step: str, node_id: str | None = None) -> None:
        if (step, node_id) == (self.step, self.node_id):
            return
        now = monotonic()
        self.stages[self.step] = self.stages.get(self.step, 0.0) + now - self.step_started
        self.step, self.node_id, self.step_started = step, node_id, now

    def timings(self) -> tuple[float, float, dict[str, float]]:
        now = monotonic()
        current = now - self.step_started
        stages = {**self.stages, self.step: self.stages.get(self.step, 0.0) + current}
        return (now - self.started) * 1000, current * 1000, {
            step: round(duration * 1000, 1) for step, duration in stages.items()
        }


# The authorized finalizer task inherits this scope; unrelated scheduler work does not.
_cancel_progress: ContextVar[TaskCancelProgress | None] = ContextVar("task_graph_cancel_progress", default=None)


def _cancel_step(graph_id: str, step: str, node_id: str | None = None) -> None:
    progress = _cancel_progress.get()
    if progress is not None and progress.graph_id == graph_id:
        progress.enter(step, node_id)
