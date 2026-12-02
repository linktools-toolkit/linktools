#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Session preview cursors never resume from an incomplete prefix."""

from linktools.ai.observe.turn_replay import TurnReplayBuffer


def test_turn_replay_retains_only_the_bounded_tail() -> None:
    buffer = TurnReplayBuffer(max_frames=2, max_bytes=100)
    assert buffer.append({"text": "a"})
    first = buffer.next_frame(0)
    assert first is not None
    assert buffer.append({"text": "b"})
    second = buffer.next_frame(1)
    assert second is not None
    assert buffer.append({"text": "c"})
    assert buffer.floor == 1
    assert buffer.next_frame(0) is None
    assert buffer.position(first[1]) == 1
    assert buffer.position(second[1]) == 2
    assert buffer.next_frame(2)[2] == {"text": "c"}
    assert buffer.append({"text": "d"})
    assert buffer.position(first[1]) is None


def test_turn_replay_uses_utf8_bytes_and_invalidates_on_oversized_frames() -> None:
    buffer = TurnReplayBuffer(max_frames=8, max_bytes=28)
    assert buffer.append({"text": "中"})
    cursor = buffer.next_frame(0)
    assert cursor is not None
    assert buffer.append({"text": "中文"})
    assert buffer.floor == 1
    assert buffer.position(cursor[1]) == 1
    assert not buffer.append({"text": "中" * 12})
    assert buffer.floor == buffer.sequence == 0
    assert buffer.position(cursor[1]) is None
    assert buffer.next_frame(0) is None
