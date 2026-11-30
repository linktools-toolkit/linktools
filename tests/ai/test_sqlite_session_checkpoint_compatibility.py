#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exercise a committed SQLite compatibility fixture produced by the stable SDK."""

import gzip
from pathlib import Path

import pytest

from ._sqlite_compat_probe import SCENARIOS, run


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_reads_and_resumes_stable_sqlite_sessions(tmp_path: Path, scenario: str) -> None:
    fixture = Path(__file__).parent / "fixtures/persistence/sqlite_session_checkpoint_04cc976.sqlite.gz"
    database = tmp_path / "session-checkpoint.sqlite"
    database.write_bytes(gzip.decompress(fixture.read_bytes()))
    await run(database, scenario, "verify")
