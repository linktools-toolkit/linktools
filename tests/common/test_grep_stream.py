#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The grep handlers consume large files as lines, not as whole inputs."""

import re
from pathlib import Path

import pytest

from linktools.commands.common import grep


def test_grep_keeps_line_numbers_and_stops_binary_at_first_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "sample"
    path.write_bytes(b"irrelevant\r\nneedle and needle\r\nneedle")
    matcher = grep.GrepMatcher(re.compile(b"needle"), lief=object(), magic=object())
    output = []
    monkeypatch.setattr(grep, "_print_match", lambda *parts: output.append(parts))
    assert matcher.on_text(str(path), "text/plain")
    assert [parts[1] for parts in output] == ["2", "3"]
    assert ["".join(map(str, parts[4:])) for parts in output] == [
        "needle and needle", "needle",
    ]

    class BinaryStream:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __iter__(self):
            yield b"needle\n"
            pytest.fail("binary matching read past its first hit")

    def open_first_hit(*_):
        return BinaryStream()

    monkeypatch.setattr(grep, "open", open_first_hit, raising=False)
    output.clear()
    assert matcher.on_binary(str(path), "application/octet-stream")
    assert output == [(str(path), "application/octet-stream", "red", " match")]
