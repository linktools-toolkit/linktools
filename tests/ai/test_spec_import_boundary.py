#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Workspace and declaration identities need no schema compiler at startup."""

import subprocess
import sys


def test_workspace_and_capability_ref_do_not_load_schema_compiler() -> None:
    code = """
import sys
from linktools.ai import spec
from linktools.ai.spec import CapabilityRef
from linktools.ai.workspace import Workspace
assert Workspace is not None
assert CapabilityRef("capability", "example", 1).to_payload()["id"] == "example"
assert not {"jsonschema", "pydantic"} & set(sys.modules)
assert set(spec.__all__) <= set(dir(spec))
exports = {}
exec("from linktools.ai.spec import *", exports)
assert set(exports) - {"__builtins__"} == set(spec.__all__)
schema = exports["canonicalize_json_schema"]
assert schema is spec.canonicalize_json_schema
assert schema({"type": "string"}) == {"type": "string"}
assert exports["canonicalize_pydantic_model_schema"] is spec.canonicalize_pydantic_model_schema
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
