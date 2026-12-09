#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process and device bridges assemble output once without changing callbacks."""

import sys
from pathlib import Path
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


@pytest.mark.parametrize("failure", ["json-error", "timeout"])
def test_goios_owned_exec_closes_pipes_while_error_is_retained(failure: str) -> None:
    if failure == "json-error":
        program = (
            "import sys, time; "
            "print('{\"level\":\"error\",\"msg\":\"fixture failed\"}', file=sys.stderr, flush=True); "
            "time.sleep(30)"
        )
        timeout, message = 5, "^fixture failed$"
    else:
        program = "import time; time.sleep(30)"
        timeout, message = 0.1, "^Timeout when executing command:"
    process = Process([sys.executable, "-c", program], stdin=PIPE, stdout=PIPE, stderr=PIPE)
    bridge = object.__new__(GoIOS)
    Bridge.__init__(bridge, SimpleNamespace(popen=lambda *args, **kwargs: process), error_type=BridgeError)

    with pytest.raises(BridgeError, match=message) as captured:
        bridge.exec(timeout=timeout)
    assert captured.value.__traceback__ is not None
    assert process.poll() is not None
    assert all(pipe.closed for pipe in (process.stdin, process.stdout, process.stderr))


def test_goios_non_owned_exec_preserves_process_and_pipes_on_timeout() -> None:
    process = Process(
        [sys.executable, "-c", "import time; time.sleep(30)"], stdin=PIPE, stdout=PIPE, stderr=PIPE,
    )
    bridge = object.__new__(GoIOS)
    Bridge.__init__(bridge, SimpleNamespace(popen=lambda *args, **kwargs: process), error_type=BridgeError)

    try:
        with pytest.raises(BridgeError, match="^Timeout when executing command:"):
            bridge.exec(timeout=0.1, kill_on_return=False)
        assert process.poll() is None
        assert all(not pipe.closed for pipe in (process.stdin, process.stdout, process.stderr))
    finally:
        process.recursive_kill()
        process.close()


def test_goios_owned_exec_leaves_caller_stdio_open(tmp_path: Path) -> None:
    with (tmp_path / "caller-stdout").open("w+b") as destination:
        process = Process(
            [sys.executable, "-c", "print('fixture output')"], stdin=PIPE, stdout=destination, stderr=PIPE,
        )
        bridge = object.__new__(GoIOS)
        Bridge.__init__(bridge, SimpleNamespace(popen=lambda *args, **kwargs: process), error_type=BridgeError)
        assert bridge.exec(timeout=5, stdout=destination) == ""
        assert process.poll() == 0
        assert process.stdin.closed and process.stderr.closed
        destination.seek(0)
        assert destination.read().splitlines() == [b"fixture output"]
