#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SQLite convenience and SQLAlchemy SQLite interoperability."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from linktools.ai.migrate import provision_metrics_database, provision_metrics_sqlite
from linktools.ai.observe import (
    MetricAggregation,
    MetricDefinition,
    MetricQuery,
    MetricSource,
    MetricType,
    MetricWindow,
    Metrics,
)
from sqlalchemy.ext.asyncio import create_async_engine


@pytest.mark.asyncio
async def test_sqlite_and_sql_backends_share_one_metric_dataset(tmp_path: Path) -> None:
    path = tmp_path / "metrics.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    raw = Metrics.sqlite(path, namespace="interop")
    sql = Metrics.sql(engine, namespace="interop")
    definition = MetricDefinition(
        name="business.interop",
        revision=1,
        observation_kind="business.interop.sample",
        source=MetricSource.measurement("value"),
        metric_type=MetricType.COUNTER,
        unit="1",
        default_aggregation=MetricAggregation.SUM,
    )
    occurred_at = datetime(2026, 9, 5, 4, 0, tzinfo=timezone.utc)
    window = MetricWindow.between(
        occurred_at - timedelta(seconds=1),
        occurred_at + timedelta(seconds=3),
    )

    try:
        await provision_metrics_database(engine)
        await raw.define(definition)
        await raw.record(
            definition.name,
            1,
            observation_id="raw",
            occurred_at=occurred_at,
        )

        await sql.define(definition)
        from_raw = await sql.query(MetricQuery(definition.name, window))
        assert from_raw.points[0].value == 1
        assert from_raw.points[0].sample_count == 1

        await sql.record(
            definition.name,
            2,
            observation_id="sql",
            occurred_at=occurred_at + timedelta(seconds=1),
        )

        raw_result = await raw.query(MetricQuery(definition.name, window))
        sql_result = await sql.query(MetricQuery(definition.name, window))
        for result in (raw_result, sql_result):
            assert result.points[0].value == 3
            assert result.points[0].sample_count == 2
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_path_level_sqlite_provisioning_supports_metrics_convenience(
    tmp_path: Path,
) -> None:
    path = tmp_path / "standalone-metrics.db"
    await provision_metrics_sqlite(path)
    metrics = Metrics.sqlite(path, namespace="standalone")
    definition = MetricDefinition(
        name="business.sqlite",
        revision=1,
        observation_kind="business.sqlite.sample",
        source=MetricSource.measurement("value"),
        metric_type=MetricType.COUNTER,
        unit="1",
        default_aggregation=MetricAggregation.SUM,
    )
    occurred_at = datetime(2026, 9, 5, 5, 0, tzinfo=timezone.utc)

    await metrics.define(definition)
    await metrics.record(
        definition.name,
        3,
        observation_id="standalone",
        occurred_at=occurred_at,
    )
    result = await metrics.query(
        MetricQuery(
            definition.name,
            MetricWindow.between(
                occurred_at - timedelta(seconds=1),
                occurred_at + timedelta(seconds=1),
            ),
        )
    )

    assert result.points[0].value == 3
    assert result.points[0].sample_count == 1


@pytest.mark.asyncio
async def test_sqlite_metric_stores_keep_database_and_provisioner_state_separate(
    tmp_path: Path,
) -> None:
    from linktools.ai.observe import build_metrics_sql_metadata

    left, right = tmp_path / "left.db", tmp_path / "right.db"
    await provision_metrics_sqlite(left)
    await provision_metrics_sqlite(right)
    first = Metrics.sqlite(left)
    second = Metrics.sqlite(right)
    name = "business.schema_isolation"
    definition = MetricDefinition(
        name=name, revision=1, observation_kind=name,
        source=MetricSource.measurement("value"), metric_type=MetricType.COUNTER, unit="1",
        default_aggregation=MetricAggregation.SUM,
    )
    await first.define(definition)
    await second.define(definition)
    await first.record(name, 1, observation_id="same")
    await second.record(name, 2, observation_id="same")

    ddl = build_metrics_sql_metadata()
    ddl.remove(ddl.tables["ai_metric_observations"])
    assert "ai_metric_observations" in build_metrics_sql_metadata().tables

    stored_first = await first.get_observation("same")
    stored_second = await second.get_observation("same")
    assert stored_first is not None and stored_second is not None
    assert stored_first.measurements[0].value == 1
    assert stored_second.measurements[0].value == 2
