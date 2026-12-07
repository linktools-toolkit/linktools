#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Author-facing tool contracts do not activate optional capability implementations."""

import subprocess
import sys


def test_lightweight_tool_contracts_do_not_import_capability_implementations() -> None:
    code = """
import sys
from linktools.ai import AgentContext as RootContext
from linktools.ai.capability import AgentContext, ToolCallRetry, ToolPrompt, ToolUsage, tool_metadata
class Notes:
    def get_tool_usage(self):
        return ToolUsage(title="Evidence", tools={"read_evidence": "Use the returned ID."})

prompt = ToolPrompt()
assert prompt.render() is None
notes = Notes()
prompt.collect(notes, available={"read_evidence"})
assert prompt.render() == "## Tool usage\\n\\n### Evidence\\n\\n**Tools**\\n- `read_evidence`: Use the returned ID."
assert ToolUsage is not None
assert AgentContext is RootContext
assert str(ToolCallRetry("try again")) == "try again"
assert tool_metadata() == {}
assert all(name not in sys.modules for name in (
    "pydantic_ai", "pydantic_ai_harness", "linktools.ai.model",
    "linktools.ai.workspace", "linktools.ai.asset",
))
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_lazy_capability_exports_keep_identity_and_star_imports() -> None:
    code = """
import pickle
from linktools.ai import capability
assert set(capability.__all__) <= set(dir(capability))
exports = {}
exec("from linktools.ai.capability import *", exports)
assert set(exports) - {"__builtins__"} == set(capability.__all__)
assert all(exports[name] is getattr(capability, name) for name in capability.__all__)
for name in ("TraceCapability", "MemoryCapability", "SessionCapability"):
    assert pickle.loads(pickle.dumps(exports[name])) is exports[name]
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_skill_declarations_do_not_activate_native_skill_tools() -> None:
    code = """
import sys
from linktools.ai.capability import SkillDefinition
assert "pydantic_ai" not in sys.modules
from linktools.ai.capability import SkillCapability
assert "pydantic_ai" in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
