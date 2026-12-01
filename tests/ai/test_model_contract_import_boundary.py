#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model binding contracts do not need the model SDK at runtime."""

import subprocess
import sys


def test_model_contracts_do_not_import_the_sdk() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from linktools.ai.model import ModelBinding, ModelInputValidator

class UserBinding:
    provider = "custom"
    model_identity = "custom:binding"
    contract = {}

    def materialize(self):
        return self

    def validate_inputs(self, value):
        pass

binding = UserBinding()
assert isinstance(binding, ModelBinding)
assert isinstance(binding, ModelInputValidator)
for module in ('pydantic_ai', 'pydantic_graph', 'httpx', 'httpx2', 'openai', 'anthropic'):
    assert module not in sys.modules, module
""",
        ],
        check=True,
        timeout=30,
    )
