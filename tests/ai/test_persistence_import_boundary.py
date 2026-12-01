#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Storage declarations don't load execution code."""

import subprocess
import sys


def test_storage_declarations_do_not_load_runtime_or_pydantic_ai() -> None:
    code = """
import sys
from linktools.ai import persistence
from linktools.ai.persistence import PersistenceDomain, PersistencePlan, PersistenceStorage, StateTurnResources

plan = PersistencePlan()
assert PersistenceStorage(plan, coordination=StateTurnResources()).plan is plan
from linktools.ai.storage import StorageRoute
assert plan.route(PersistenceDomain.CONVERSATION) == StorageRoute.memory()
assert not {"pydantic_ai", "pydantic_ai_harness", "sqlalchemy", "linktools.ai.persistence.snapshots",
            "linktools.ai.persistence._step_store", "linktools.ai.runtime._runtime_service"} & set(sys.modules)

assert set(persistence.__all__) <= set(dir(persistence))
exports = {}
exec("from linktools.ai.persistence import *", exports)
assert set(exports) - {"__builtins__"} == set(persistence.__all__)
assert all(exports[name] is getattr(persistence, name) for name in persistence.__all__)
from linktools.ai.persistence._runtime_state import Persistence
from linktools.ai.persistence._step_store import SqlStepStore
assert exports["Persistence"] is Persistence
assert exports["SqlStepStore"] is SqlStepStore
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
