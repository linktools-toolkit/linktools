#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A workspace without configuration does not need YAML or persistence."""

import subprocess
import sys
from pathlib import Path


def test_load_workspace_defers_yaml_until_config_exists(tmp_path: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path

from linktools.ai.workspace import Workspace

root = Path(sys.argv[1])
workspace = Workspace.load(root)
assert workspace.config == {}
for module in ('yaml', 'linktools.ai.spec', 'linktools.ai.storage', 'sqlite3'):
    assert module not in sys.modules, module

config = workspace.storage_root / 'config.yaml'
config.parent.mkdir()
config.write_text('settings: {enabled: true}', encoding='utf-8')
assert Workspace.load(root).config == {'settings': {'enabled': True}}
assert 'yaml' in sys.modules

from linktools.ai.spec import DEFAULT_REPOSITORY_INSTRUCTION_BYTES, DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS

assert workspace.policy.max_repository_instruction_bytes == DEFAULT_REPOSITORY_INSTRUCTION_BYTES
assert workspace.policy.max_repository_instruction_documents == DEFAULT_REPOSITORY_INSTRUCTION_DOCUMENTS
""",
            str(tmp_path),
        ],
        check=True,
        timeout=30,
    )
