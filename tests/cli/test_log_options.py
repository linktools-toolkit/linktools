#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global log display flags work through the real command parser."""

import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest

from linktools.cli import BaseCommandGroup, subcommand, subcommand_argument

if TYPE_CHECKING:
    from pathlib import Path


class _Command(BaseCommandGroup):
    def __init__(self) -> None:
        self.execute = Mock(return_value=0)

    @subcommand("up")
    @subcommand_argument("names", nargs="*")
    def up(self, names: "list[str]") -> int:
        return self.execute(names=names)


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch) -> _Command:
    result = _Command()
    manager = result.environ.logging
    monkeypatch.setattr(manager, "get_handler", lambda: object())
    monkeypatch.setattr(manager, "set_show_time", Mock())
    monkeypatch.setattr(manager, "set_show_level", Mock())
    return result


@pytest.mark.parametrize("flag,setting,expected", [
    ("--time", "time", True),
    ("--no-time", "time", False),
    ("--level", "level", True),
    ("--no-level", "level", False),
])
@pytest.mark.parametrize("after_subcommand", [False, True])
def test_log_options_apply_before_or_after_subcommand(
    command: _Command, flag: str, setting: str, expected: bool, after_subcommand: bool,
) -> None:
    args = ["up", "nginx", flag] if after_subcommand else [flag, "up", "nginx"]

    assert command(args) == 0

    command.execute.assert_called_once_with(names=["nginx"])
    getattr(command.environ.logging, "set_show_" + setting).assert_called_once_with(expected)
    other = "level" if setting == "time" else "time"
    getattr(command.environ.logging, "set_show_" + other).assert_not_called()


@pytest.mark.parametrize("setting", ["time", "level"])
def test_log_options_preserve_order_across_subcommand(command: _Command, setting: str) -> None:
    assert command(["--" + setting, "up", "nginx", "--no-" + setting, "--" + setting]) == 0

    command.execute.assert_called_once_with(names=["nginx"])
    assert getattr(command.environ.logging, "set_show_" + setting).call_args_list == [
        call(True), call(False), call(True),
    ]


def test_log_options_leave_display_unchanged_when_omitted(command: _Command) -> None:
    assert command(["up", "nginx"]) == 0

    command.execute.assert_called_once_with(names=["nginx"])
    command.environ.logging.set_show_time.assert_not_called()
    command.environ.logging.set_show_level.assert_not_called()


class _ChoicesCommand(BaseCommandGroup):
    @subcommand("use")
    @subcommand_argument("mode", choices=("local", "remote"))
    def use(self, mode: str) -> int:
        return 0


def test_invalid_positional_choice_names_argument(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exc_info:
        _ChoicesCommand()(["use", "invalid"])

    assert exc_info.value.code == 2
    assert "argument mode: invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("entry", ["cli", "rich"])
def test_file_logging_does_not_import_rich(entry: str, tmp_path: "Path") -> None:
    target = tmp_path / "command.log"
    result = subprocess.run(
        [sys.executable, "-c", """
import os
import sys
from linktools.cli import BaseCommand
from linktools.core import environ
from linktools.rich import init_logging

mode, path = sys.argv[1:]
assert 'rich' not in sys.modules
if mode == 'cli':
    class Command(BaseCommand):
        def init_arguments(self, parser):
            pass

        def run(self, args):
            self.logger.info('wrote file log')

    os.environ['LINKTOOLS_LOG_FILE'] = path
    assert Command().main([]) == 0
else:
    init_logging(log_file=path)
    environ.logger.info('wrote file log')
assert 'rich' not in sys.modules
""", entry, str(target)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "wrote file log" in target.read_text(encoding="utf-8")


@pytest.mark.parametrize("debug,fail", [(False, False), (True, False), (False, True), (True, True)])
def test_command_exit_does_not_evaluate_unused_lazy_values(debug: bool, fail: bool) -> None:
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
from linktools.cli import BaseCommand
from linktools.runtime import lazy_load

calls = []
debug, fail = (arg == 'True' for arg in sys.argv[1:])

class Command(BaseCommand):
    def init_arguments(self, parser):
        pass

    def run(self, args):
        context = {
            'used': lazy_load(lambda: calls.append('used') or 'value'),
            'unused': lazy_load(lambda: calls.append('unused') or 'private-placeholder'),
        }
        assert str(context['used']) == 'value'
        if fail:
            raise RuntimeError('synthetic failure')

assert Command().main(['--debug'] if debug else []) == int(fail)
assert calls == ['used'], calls
""", str(debug), str(fail)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    if fail:
        assert "synthetic failure" in result.stderr + result.stdout
