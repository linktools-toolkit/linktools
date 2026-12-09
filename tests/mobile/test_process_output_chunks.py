#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process and device bridges assemble output once without changing callbacks."""

import sys
from subprocess import PIPE
from types import SimpleNamespace

import pytest

from linktools.mobile._base import Bridge, BridgeError
from linktools.mobile.ios._ios import GoIOS
from linktools.runtime import Process
from linktools.types import Timeout


@pytest.mark.parametrize("chunk", [bytes, str])
@pytest.mark.parametrize("consume", [Process.exec, Bridge._exec, GoIOS._exec])
def test_process_consumers_preserve_output_callbacks_and_cleanup(chunk, consume) -> None:
    calls = []
    fetched = [
        (b" first\n", None), (None, b"warning\n"),
        (b"second\n", None), (None, b"second warning\n"),
    ]

    def make(value):
        return chunk(value if chunk is bytes else value.decode())

    process = SimpleNamespace(
        fetch=lambda **_: ((None if x is None else make(x), None if y is None else make(y))
                           for x, y in fetched),
        poll=lambda: 0,
        recursive_kill=lambda: calls.append("reap"),
        close=lambda: calls.append("close"),
    )
    if consume is Process.exec:
        messages = []
        out = consume(process, on_stdout=messages.append, on_stderr=messages.append)
        assert messages == [" first", "warning", "second", "second warning"]
        assert calls == ["reap", "close"]
    else:
        out = consume(SimpleNamespace(_error_type=BridgeError), process, Timeout(5), False, False)
        assert calls == []
    assert out == "first\nsecond"


@pytest.mark.parametrize("text", [True, False])
def test_process_real_child_raises_complete_stderr(text) -> None:
    process = Process([
        sys.executable, "-c",
        "import sys; print('error one', file=sys.stderr); print('error two', file=sys.stderr); sys.exit(3)",
    ], stdout=PIPE, stderr=PIPE, text=text)
    with pytest.raises(BridgeError, match="error one\nerror two"):
        process.exec(timeout=5, error_type=BridgeError)
    assert process.poll() == 3
    assert process.stdout.closed and process.stderr.closed
