#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The grep command loads optional binary-analysis dependencies only when run."""

import builtins
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from linktools.cli import CommandError

if TYPE_CHECKING:
    from pathlib import Path


def test_grep_import_does_not_load_optional_dependencies() -> None:
    for name in list(sys.modules):
        if name.split(".")[0] in ("lief", "magic"):
            del sys.modules[name]

    import linktools.commands.common.grep  # noqa: F401

    assert "lief" not in sys.modules
    assert "magic" not in sys.modules


def test_grep_reports_missing_optional_dependencies_when_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def blocking_import(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".")[0] in ("lief", "magic"):
            raise ImportError("No module named '%s'" % name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocking_import)

    from linktools.commands.common.grep import Command

    with pytest.raises(CommandError):
        Command().run(
            SimpleNamespace(ignore_case=False, pattern="needle", files=[])
        )


def test_grep_loads_rich_only_to_render_matches(tmp_path: "Path") -> None:
    source = tmp_path / "sample.txt"
    source.write_text("nothing here\nfirst [tag] needle and needle\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", """
import re
import sys

from linktools.commands.common.grep import GrepMatcher, command
assert 'rich' not in sys.modules
try:
    command(['--help'])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('help did not exit')
assert 'rich' not in sys.modules

matcher = GrepMatcher(re.compile(b'needle'), lief=object(), magic=object())
assert matcher.match_content(b'nothing here') == []
assert 'rich' not in sys.modules
assert matcher.on_text(sys.argv[1], 'text/plain')
assert 'rich' in sys.modules
""", source.name],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "--ignore-case" in result.stdout
    assert result.stdout.splitlines()[-1] == f"{source.name}:2: first [tag] needle and needle"
