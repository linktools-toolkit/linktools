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


def test_storage_sql_exports_only_load_the_requested_implementation() -> None:
    code = """
from importlib import import_module, reload
import sys
from linktools.ai import storage
from linktools.ai.storage import StorageRoute

prefix = "linktools.ai.storage."
sql_modules = {prefix + name for name in ("_database", "_dialects", "_object_sql", "_sqlite_driver")}
drivers = {"sqlalchemy", "aiosqlite", "asyncmy", "asyncpg"}
assert StorageRoute.memory().kind == "memory"
assert set(storage.__all__) <= set(dir(storage))
assert not (sql_modules | drivers) & sys.modules.keys()

from linktools.ai.storage import SqlStorageContext
assert SqlStorageContext is import_module("._database", prefix[:-1]).SqlStorageContext
assert prefix + "_object_sql" not in sys.modules
assert prefix + "_sqlite_driver" not in sys.modules
assert not drivers & sys.modules.keys()

from linktools.ai.storage import SqlObjectStore
assert SqlObjectStore is import_module("._object_sql", prefix[:-1]).SqlObjectStore
assert not drivers & sys.modules.keys()

exports = {}
exec("from linktools.ai.storage import *", exports)
assert set(exports) - {"__builtins__"} == set(storage.__all__)
assert all(exports[name] is getattr(storage, name) for name in storage.__all__)
assert reload(storage).SqlStorageContext is SqlStorageContext
assert not drivers & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
