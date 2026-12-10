#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A lagged observer uses one snapshot even while its producer advances."""

from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from linktools.ai.execution import ModelInteractionItem, TaskModelProjection
from linktools.ai.execution.projection import ModelProgress, SharedModelProjection


@pytest.mark.asyncio
async def test_lagged_shared_projection_uses_one_snapshot_across_yields(monkeypatch: pytest.MonkeyPatch) -> None:
    def model(sequence: int, status: str) -> TaskModelProjection:
        return TaskModelProjection(
            ModelInteractionItem(
                "execution", 1, 0, sequence, "test", sequence, None, {}, {}, None,
                status, None, None, None, content_included=False, started_at=datetime.now(timezone.utc),
            ),
            "execution", None, None, "durable_history", datetime.now(timezone.utc),
        )

    first, second = ("execution", 1, 1), ("execution", 1, 2)
    third = ("execution", 1, 3)
    sample = SimpleNamespace(
        generation=3,
        rows={first: model(1, "SUCCEEDED"), second: model(2, "RUNNING")},
    )

    async def wait(_: int) -> int:
        return sample.generation

    sample.wait = wait
    viewer = SharedModelProjection(object(), object(), ModelProgress())
    monkeypatch.setattr(viewer, "arm", lambda _: None)
    viewer._samples["execution"] = sample
    viewer._delivered["execution"] = viewer.generations["execution"] = 1
    viewer.views["execution"] = ("node", object(), 2)
    viewer.rows[first] = model(1, "RUNNING")

    stream = viewer.refresh("execution")
    node, item = await anext(stream)
    assert (node, item.item.model_request_seq, item.item.status, item.item.depth) == ("node", 1, "SUCCEEDED", 2)

    pending = sample.rows[second]
    sample.rows[second] = replace(pending, item=replace(pending.item, status="SUCCEEDED"))
    sample.rows[third] = model(3, "RUNNING")
    sample.updates = ((second, sample.rows[second]), (third, sample.rows[third]))
    sample.generation = 4
    assert [(row.item.model_request_seq, row.item.status) async for _, row in stream] == [(2, "RUNNING")]
    assert [(row.item.model_request_seq, row.item.status) async for _, row in viewer.refresh("execution")] == [
        (2, "SUCCEEDED"), (3, "RUNNING"),
    ]
