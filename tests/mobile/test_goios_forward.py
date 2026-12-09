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
