#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public facade contracts do not preload optional implementations."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("domain", "contract", "deferred_export", "deferred_module"),
    [
        ("model", "ModelBinding", "create_model_binding", "._factory"),
        ("workspace", "Workspace", "LocalWorkspaceBackend", "._local_sandbox"),
        ("task", "TaskGraph", "open_local_task_graph_service", "._api"),
        ("task", "TaskGraph", "LocalTaskGraphLauncher", "._local"),
        ("task", "TaskGraph", "DefaultTaskGraphService", "._service_impl"),
    ],
)
def test_public_contract_import_defers_implementation(
    domain: str, contract: str, deferred_export: str, deferred_module: str,
) -> None:
    code = """
from importlib import import_module, reload
import sys

name, contract, deferred_export, deferred_module = sys.argv[1:]
facade = import_module(name)
assert getattr(facade, contract).__name__ == contract
assert set(facade.__all__) <= set(dir(facade))
assert not hasattr(facade, "_unknown_public_attribute")
assert name + deferred_module not in sys.modules

exported = getattr(facade, deferred_export)
owner = import_module(deferred_module, name)
assert exported is getattr(owner, deferred_export)

exports = {}
exec("from " + name + " import *", exports)
assert exports.pop("__builtins__")
assert set(exports) == set(facade.__all__)
assert exports[deferred_export] is exported

replacement = object()
setattr(owner, deferred_export, replacement)
try:
    reload(facade)
    assert getattr(facade, deferred_export) is replacement
finally:
    setattr(owner, deferred_export, exported)
    reload(facade)
"""
    subprocess.run(
        [sys.executable, "-c", code, f"linktools.ai.{domain}", contract, deferred_export, deferred_module],
        check=True,
    )
