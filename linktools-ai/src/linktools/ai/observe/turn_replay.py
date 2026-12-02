#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bounded, process-local replay for session turn preview frames."""

import json
import secrets
from collections import deque

from ..core import JsonValue


class TurnReplayBuffer:
    """Retain projected preview frames, never an authoritative turn result.

    A cursor is valid only for the current buffer epoch and retained range.
    The caller owns authorization, projection and what to do on a replay gap.
    """

    def __init__(self, *, max_frames: int, max_bytes: int) -> None:
        if max_frames < 1 or max_bytes < 1:
            raise ValueError("Turn replay limits must be positive")
        self._max_frames = max_frames
        self._max_bytes = max_bytes
        self._frames: deque[tuple[int, int, dict[str, JsonValue]]] = deque()
        self.reset()

    def reset(self) -> None:
        """Invalidate all existing cursors and discard retained frames."""
        self._epoch = secrets.token_hex(12)
        self._sequence = self._size = 0
        self._frames.clear()

    @property
    def epoch(self) -> str:
        return self._epoch

    @property
    def sequence(self) -> int:
        return self._sequence

    @property
    def floor(self) -> int:
        """Earliest offset from which all subsequent frames are available."""
        return self._frames[0][0] - 1 if self._frames else self._sequence

    def position(self, cursor: str) -> int | None:
        epoch, sep, offset = cursor.partition(".")
        if epoch != self._epoch or not sep or not (offset.isascii() and offset.isdecimal() and len(offset) <= 16):
            return None
        sequence = int(offset)
        return sequence if self.floor <= sequence <= self._sequence else None

    def append(self, frame: dict[str, JsonValue]) -> bool:
        size = len(json.dumps(frame, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if size > self._max_bytes:
            self.reset()
            return False
        while self._frames and (len(self._frames) >= self._max_frames or self._size + size > self._max_bytes):
            _, removed, _ = self._frames.popleft()
            self._size -= removed
        self._sequence += 1
        self._frames.append((self._sequence, size, frame))
        self._size += size
        return True

    def next_frame(self, after: int) -> tuple[int, str, dict[str, JsonValue]] | None:
        if not self.floor <= after < self._sequence:
            return None
        number, _, frame = self._frames[after - self.floor]
        return number, f"{self._epoch}.{number}", frame


__all__ = ["TurnReplayBuffer"]
