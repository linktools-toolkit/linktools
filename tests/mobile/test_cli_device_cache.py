#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Device selection, not parser construction, owns the cache lifetime."""

from argparse import ArgumentParser
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from linktools.core import Environ
from linktools.mobile.cli import AndroidCommandMixin, DeviceCommandMixin, IOSCommandMixin

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Callable

    from pytest import MonkeyPatch


@pytest.mark.parametrize("add_options,args", [
    (DeviceCommandMixin.add_device_options, ["--id", "test-device"]),
    (AndroidCommandMixin.add_android_options, ["--serial", "test-device"]),
    (IOSCommandMixin.add_ios_options, ["--udid", "test-device"]),
])
def test_device_argument_parsing_has_no_cache_side_effect(
    add_options: "Callable", args: "list[str]", tmp_path: "Path", monkeypatch: "MonkeyPatch",
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    env = Environ()
    parser = ArgumentParser()
    add_options(SimpleNamespace(environ=env), parser)

    assert "--last" in parser.format_help()
    assert parser.parse_args(args).device_selector is not None
    assert not env.paths.cache.exists()


def test_android_last_device_is_persisted_on_selection(tmp_path: "Path", monkeypatch: "MonkeyPatch") -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    env = Environ()
    parser = ArgumentParser()
    AndroidCommandMixin.add_android_options(SimpleNamespace(environ=env), parser)
    args = parser.parse_args(["--serial", "test-device"])
    args.device_selector.func(object())

    assert (env.paths.cache / "cache.db").is_file()
    try:
        args = parser.parse_args(["--last"])
        assert args.device_selector.func(object()).id == "test-device"
    finally:
        env.cache.close()
