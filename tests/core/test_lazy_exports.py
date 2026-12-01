#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public facades expose real objects without importing unrelated leaves."""

import subprocess
import sys
import textwrap

import pytest


def _probe(code: str) -> None:
    completed = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("module,name,owner,unrelated", [
    ("linktools.core", "select_entry_points", "linktools.core._entrypoint", "linktools.core._environ"),
    ("linktools.system", "get_system", "linktools.system._platform", "linktools.system._shell"),
    ("linktools.runtime", "EventBus", "linktools.runtime._events", "linktools.runtime._process"),
    ("linktools.utils", "get_md5", "linktools.utils._hash", "linktools.utils._archive"),
])
def test_public_name_loads_its_actual_owner(module: str, name: str, owner: str, unrelated: str) -> None:
    _probe(f"""
        import sys
        from importlib import import_module, reload

        module = import_module({module!r})
        assert {owner!r} not in sys.modules
        assert {name!r} in module.__all__ and {name!r} in dir(module)
        assert {name!r} not in vars(module)
        assert not hasattr(module, "not_an_export")
        actual = getattr(module, {name!r})
        assert actual is getattr(import_module({owner!r}), {name!r})
        assert vars(module)[{name!r}] is actual
        assert {unrelated!r} not in sys.modules
        assert {name!r} not in vars(reload(module))
        assert getattr(module, {name!r}) is actual
    """)


def test_module_and_aliased_names_are_star_importable() -> None:
    _probe("""
        import sys
        import linktools.cli as cli
        import linktools.utils as utils

        assert "linktools.cli.argparse" not in sys.modules
        assert cli.argparse is sys.modules["linktools.cli.argparse"]
        assert "linktools.cli._command" not in sys.modules
        from linktools.utils import *
        from linktools.utils._common import cast_bool, cast_int
        assert bool is cast_bool and int is cast_int
        assert utils.int is cast_int
    """)


def test_optional_git_and_ssh_are_not_required_for_facade_import() -> None:
    _probe("""
        import sys
        from linktools import git, ssh

        assert "dulwich" not in sys.modules
        assert "paramiko" not in sys.modules
        assert git.GitProgressStream.__module__ == "linktools.git._progress"
        assert ssh.SSHError.__module__ == "linktools.errors"
        assert "dulwich" not in sys.modules and "paramiko" not in sys.modules

        sys.modules["paramiko"] = None
        from linktools.errors import ModuleError
        client = ssh.SSHClient
        assert ssh.SSHClient is client
        try:
            client()
        except ModuleError as error:
            assert "optional dependency extra `ssh`" in str(error)
        else:
            raise AssertionError("missing extra did not fail when used")
    """)


def test_core_read_only_paths_do_not_load_execution_or_compression() -> None:
    _probe("""
        import sys

        from linktools.cli import BaseCommand
        from linktools.core import ConfigStore, DownloadRequest, ToolDefinition, environ

        assert environ.get_path("assets").name == "assets"
        assert "gzip" not in sys.modules
        assert "subprocess" not in sys.modules
        assert "linktools.runtime._process" not in sys.modules
        assert "linktools.runtime._proxy" not in sys.modules
        assert "linktools.system._stub" not in sys.modules
        assert "urllib.request" not in sys.modules

        from linktools.utils import gzip_compress, list2cmdline

        assert gzip_compress("test").startswith(b"\\x1f\\x8b")
        assert list2cmdline(["a b"]) == '"a b"'
    """)
