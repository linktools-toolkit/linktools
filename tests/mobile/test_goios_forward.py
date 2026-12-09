#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pytest

from linktools.mobile.ios import _ios
from linktools.runtime import Process


class ForwardProcess(Process):
    def fetch(self, timeout: Any = None) -> Iterator[tuple[str | None, str | None]]:
        self.inspected = True
        return super().fetch(timeout=timeout)


class ForwardDevice:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.children: list[ForwardProcess] = []

    def popen(self, *args: Any, **kwargs: Any) -> ForwardProcess:
        output = self.outputs[min(len(self.children), len(self.outputs) - 1)]
        if output:
            level = "fatal" if output == "fixture fatal" else "info"
            line = json.dumps({"level": level, "msg": output})
            script = f"import time; print({line!r}, flush=True); time.sleep(30)"
        else:
            script = "print('not ready', flush=True)"
        process = ForwardProcess([sys.executable, "-c", script], **kwargs)
        process.inspected = False
        self.children.append(process)
        return process


@pytest.fixture
def forward_device(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[list[str]], ForwardDevice]]:
    devices = []

    def create(outputs: list[str]) -> ForwardDevice:
        device = ForwardDevice(outputs)
        devices.append(device)
        return device

    monkeypatch.setattr(_ios, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(_ios, "is_port_free", lambda _: False)
    yield create
    for device in devices:
        for child in device.children:
            if child.poll() is None:
                child.recursive_kill()
            child.close()


def test_forward_retry_closes_old_pipes_and_stop_closes_active_pipes(forward_device: Callable[[list[str]], ForwardDevice]) -> None:
    device = forward_device(["", "Start listening on port"])
    forward = _ios.GoIOSForward(device, 1111, 2222)
    first, active = device.children
    assert first.poll() == 0 and first.stdout.closed and first.stderr.closed
    assert active.poll() is None and not active.stdout.closed and not active.stderr.closed
    forward.stop()
    forward.stop()
    assert active.poll() is not None and active.stdout.closed and active.stderr.closed


def test_forward_fatal_error_closes_pipes_while_error_is_retained(forward_device: Callable[[list[str]], ForwardDevice]) -> None:
    device = forward_device(["fixture fatal"])
    with pytest.raises(_ios.GoIOSError, match="^fixture fatal$") as captured:
        _ios.GoIOSForward(device, 1111, 2222)
    assert captured.value.__traceback__ is not None
    child, = device.children
    assert child.poll() is not None and child.stdout.closed and child.stderr.closed


def test_forward_starts_no_uninspected_process_after_last_failed_attempt(forward_device: Callable[[list[str]], ForwardDevice]) -> None:
    device = forward_device([""])
    with pytest.raises(_ios.GoIOSError, match="^Run ios forward failed$"):
        _ios.GoIOSForward(device, 1111, 2222)
    assert len(device.children) == 5
    assert all(child.inspected for child in device.children)
    assert all(child.poll() == 0 and child.stdout.closed and child.stderr.closed for child in device.children)


@pytest.mark.parametrize("log_prefix", [b"", b"e", "Ł".encode("utf-8"), b"\xff"])
def test_forward_drains_both_pipes_between_connections(log_prefix: bytes) -> None:
    import socket
    from threading import enumerate as active_threads

    output_threads = {t for t in active_threads() if t.name == "go-ios-forward-output"}
    # A connection is acknowledged only after the child writes its accept log.
    # Both streams produce far more than a pipe can hold over the full sequence.
    script = """
import json, socket, sys
port, log_prefix = int(sys.argv[1]), bytes.fromhex(sys.argv[2])
with socket.socket() as server:
    server.bind(("127.0.0.1", port))
    server.listen()
    print(json.dumps({"level": "info", "msg": "Start listening on port"}), flush=True)
    while True:
        with server.accept()[0] as client:
            if log_prefix:
                print("o" * 3072, flush=True)
                sys.stderr.buffer.write(log_prefix + b"e" * 3072 + bytes([10]))
                sys.stderr.buffer.flush()
            client.sendall(b"1")
"""
    class LoopbackDevice:
        def popen(self, _command, local_port, _remote_port, **kwargs):
            # Simulate the OS locale for callers that do not supply an encoding.
            kwargs.setdefault("encoding", "cp1252")
            self.child = Process(
                [sys.executable, "-c", script, str(local_port), log_prefix.hex()],
                **kwargs,
            )
            return self.child

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    device = LoopbackDevice()
    with _ios.GoIOSForward(device, port, 2222):
        completed = 0
        for _ in range(64):
            with socket.create_connection(("127.0.0.1", port), timeout=1) as conn:
                conn.settimeout(1)
                try:
                    ack = conn.recv(1)
                except TimeoutError:
                    pytest.fail(f"only {completed}/64 connections acknowledged; child exit={device.child.poll()}")
                assert ack == b"1"
                completed += 1
        assert completed == 64
    assert device.child.poll() is not None and device.child.stdout.closed and device.child.stderr.closed
    assert {t for t in active_threads() if t.name == "go-ios-forward-output"} == output_threads
