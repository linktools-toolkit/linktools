#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import faulthandler
import hashlib
import signal
import sys
from collections.abc import Generator
from types import FrameType

import pytest

pytest.register_assert_rewrite("tests.ai._session_tool_test_helpers")

pytest_plugins = (
    "tests.ai._metrics_server_test_helpers",
)

_TIMEOUT_SECONDS = 90


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(
    item: pytest.Item,
    nextitem: pytest.Item | None,
) -> Generator[None, None, None]:
    del nextitem
    if sys.platform == "win32":
        yield
        return
    capture = item.config.pluginmanager.getplugin("capturemanager")

    def raise_timeout(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        if capture is None:
            faulthandler.dump_traceback()
        else:
            with capture.global_and_fixture_disabled():
                faulthandler.dump_traceback()
        raise KeyboardInterrupt("diagnostic per-test timeout")

    previous = signal.signal(signal.SIGALRM, raise_timeout)
    signal.alarm(_TIMEOUT_SECONDS)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.fixture(autouse=True)
def native_step_database(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep native checkpoints durable across recreated stores and subprocesses."""
    identity = hashlib.sha256(request.node.nodeid.encode()).hexdigest()
    database = tmp_path_factory.getbasetemp() / "native-steps" / (identity + ".db")
    monkeypatch.setenv("LINKTOOLS_TEST_STEP_DATABASE", str(database))
