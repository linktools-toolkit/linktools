#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional mobile SDKs are loaded by execution, not discovery or help."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("module,missing,extra,args", [
    ("android.cert", "OpenSSL", "ssl", ["info", "fixture.pem"]),
    ("android.frida", "frida", "frida", ["--eval", "fixture"]),
    ("ios.frida", "frida", "frida", ["--eval", "fixture"]),
    ("android.objection", "frida", "frida", []),
    ("ios.objection", "frida", "frida", []),
    ("ios.scp", "paramiko", "ssh", [":source", "target"]),
    ("ios.ssh", "paramiko", "ssh", []),
])
def test_optional_mobile_command_shows_help_then_reports_missing_dependency(
    module: str, missing: str, extra: str, args: "list[str]", tmp_path: Path,
) -> None:
    result = subprocess.run(
        [sys.executable, "-c", """
import builtins
import os
import shutil
import sys
from importlib import import_module

module, missing, root, *args = sys.argv[1:]
os.environ['LINKTOOLS_PATH'] = root
shutil.which = lambda name: None

attempts = []
real_import = builtins.__import__
def block_optional(name, *args, **kwargs):
    if name == missing:
        attempts.append(name)
        raise ModuleNotFoundError(name, name=name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = block_optional

command = import_module('linktools.commands.' + module).command
assert command.main(['--help']) == 0
assert attempts == []
assert command.main(args) == 2
assert attempts
""", module, missing, str(tmp_path), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert f"linktools-mobile[{extra}]" in result.stdout + result.stderr


def test_optional_extra_does_not_mask_missing_transitive_dependency() -> None:
    from linktools.mobile.cli import require_mobile_extra

    error = ModuleNotFoundError("transitive dependency is broken", name="different_package")
    with pytest.raises(ModuleNotFoundError) as caught:
        with require_mobile_extra("frida", "frida"):
            raise error
    assert caught.value is error


def test_ios_ssh_can_use_openssh_without_loading_paramiko(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from linktools.commands.ios import ssh

    real_import = builtins.__import__

    def import_without_paramiko(name: str, *args: object, **kwargs: object) -> object:
        assert name != "paramiko"
        return real_import(name, *args, **kwargs)

    process = Mock()
    process.call.return_value = 0
    popen = Mock(return_value=process)
    forward = Mock(return_value=nullcontext())
    device = SimpleNamespace(forward=forward)
    monkeypatch.setattr(builtins, "__import__", import_without_paramiko)
    monkeypatch.setattr(ssh.shutil, "which", lambda _: "/usr/bin/ssh")
    monkeypatch.setattr(ssh, "get_free_port", lambda: 49152)
    monkeypatch.setattr(ssh, "popen", popen)

    args = SimpleNamespace(
        device_selector=SimpleNamespace(select=lambda: device),
        port=22, username="root", ssh_args=["echo", "hello"],
    )
    assert ssh.Command().run(args) == 0
    forward.assert_called_once_with(49152, 22)
    assert popen.call_args[0][0] == "/usr/bin/ssh"
    process.call.assert_called_once_with()
