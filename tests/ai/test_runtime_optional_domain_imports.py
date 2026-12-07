#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional producer engines load at their existing bind boundaries."""

import subprocess
import sys


def test_agent_runtime_does_not_load_optional_engines_until_bind() -> None:
    code = """
import asyncio
import sys
from pydantic_ai.models.test import TestModel
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime import Runtime, RuntimeFeatures

task_module = "linktools.ai.task.engine"
evaluation_module = "linktools.ai.evaluation.engine"
assert task_module not in sys.modules and evaluation_module not in sys.modules

class OfflineBinding:
    route_id = "default"
    provider = "test"
    model_identity = "test:offline"
    model_digest = "a" * 64
    contract = {"provider": "test", "model": "offline", "input_mime_types": []}

    def materialize(self):
        return TestModel(custom_output_text="offline answer")

async def main():
    features = RuntimeFeatures()
    features.model("default", OfflineBinding())
    features.agent("default", model="default")
    async with Runtime.open("optional-domains", features=features, storage=PersistenceStorage.in_memory()) as runtime:
        assert task_module not in sys.modules and evaluation_module not in sys.modules
        reply = await runtime.agents.get().run("hello")
        assert reply.result.status.value == "SUCCEEDED"
        assert task_module not in sys.modules and evaluation_module not in sys.modules
        engine = await runtime.tasks.create()
        assert task_module in sys.modules and evaluation_module not in sys.modules
        evaluations = await runtime.evaluations.create(engine)
        assert evaluation_module in sys.modules
    assert evaluations.closed

asyncio.run(main())
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr


def test_lazy_exports_reload_from_their_actual_owners() -> None:
    code = """
from importlib import import_module, reload

for name, symbol, owner in (
    ("", "RuntimeFeatures", ".runtime"),
    ("runtime", "RuntimeFeatures", "._features"),
    ("migrate", "build_sql_schema_metadata", "._database"),
    ("persistence", "Persistence", "._runtime_state"),
    ("capability", "FileSystemCapability", "._filesystem"),
    ("spec", "canonicalize_json_schema", "._schema"),
):
    facade = import_module("linktools.ai" + ("." + name if name else ""))
    implementation = import_module(owner, facade.__name__)
    assert getattr(facade, symbol) is getattr(implementation, symbol)
    original = getattr(implementation, symbol)
    replacement = object()
    try:
        setattr(implementation, symbol, replacement)
        reload(facade)
        assert getattr(facade, symbol) is replacement
    finally:
        setattr(implementation, symbol, original)
        reload(facade)
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
