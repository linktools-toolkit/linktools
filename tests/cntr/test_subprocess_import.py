#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Import cntr's public modules in a fresh interpreter.

A fresh interpreter is required because sys.modules in the pytest process can
hide import cycles that only surface on a module's first import.
"""
import subprocess
import sys
from pathlib import Path

_CHECK = """
import linktools.cntr.container
import linktools.cntr.manager
import linktools.cntr.__main__
from linktools.cntr.__main__ import command
assert command is not None
"""


def test_public_modules_import_in_a_fresh_interpreter():
    result = subprocess.run(
        [sys.executable, "-c", _CHECK],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_cli_help_runs_in_a_fresh_interpreter():
    result = subprocess.run(
        [sys.executable, "-m", "linktools.cntr", "--help"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_public_error_does_not_load_container_or_manager() -> None:
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
from linktools.cntr import ContainerError
from linktools.cntr.errors import ContainerError as original

assert ContainerError is original
assert "linktools.cntr.container" not in sys.modules
assert "linktools.cntr.manager" not in sys.modules
"""],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_container_loads_template_dependencies_only_when_needed(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", """
import os
import sys
from pathlib import Path

from linktools.cntr import BaseContainer, ContainerManager
from linktools.cntr.errors import ContainerTemplateError
from linktools.core import Environ

root = Path(sys.argv[1])
os.environ["LINKTOOLS_PATH"] = str(root)
manager = ContainerManager(Environ())

class StandaloneContainer(BaseContainer):
    @property
    def containers(self):
        return {}

assert StandaloneContainer(manager, root, "example").docker_compose is None
assert "jinja2" not in sys.modules
assert "yaml" not in sys.modules

container = StandaloneContainer(manager, root, "example")
source = root / "compose.yml"
source.write_text("services:\\n  app:\\n    image: '{{ image }}'\\n", encoding="utf-8")
assert container.render_template(source, image="busybox") == "services:\\n  app:\\n    image: 'busybox'"
assert "jinja2" in sys.modules
assert "yaml" not in sys.modules

source.write_text("services: {app: {image: busybox}}", encoding="utf-8")
assert container.docker_compose["services"]["app"]["image"] == "busybox"
assert "yaml" in sys.modules

source.write_text("{{", encoding="utf-8")
try:
    container.render_template(source)
except ContainerTemplateError:
    pass
else:
    raise AssertionError("invalid templates must raise ContainerTemplateError")
""", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
