#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metric retention deletes expired rows and honors existing retained receipts."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from linktools.ai.errors import AIError, ErrorCode
from linktools.ai.migrate import provision_metrics_database
from linktools.ai.observe import (
    MetricAggregation, MetricDefinition, MetricMeasurement, MetricQuery,
    MetricSource, MetricType, MetricWindow, Metrics, Observation,
    build_metrics_sql_metadata,
)
from linktools.ai.observe import _query
from linktools.ai.observe._memory import InMemoryMetricStore
from linktools.ai.observe._sql import SqlMetricStore
from linktools.ai.observe._sqlite import SQLiteMetricStore
from linktools.ai.observe._store import MetricStore

_START = datetime(2026, 10, 10, tzinfo=timezone.utc)
_BEFORE = _START + timedelta(seconds=1)
_END = _START + timedelta(seconds=2)
_REASON = "metric_observation_pruned"


def _observation(identity: str, *, occurred_at: datetime = _START) -> Observation:
    return Observation(
        version=1, observation_id=identity, kind="app.retention",
        occurred_at=occurred_at, source_namespace="source", tenant_id="tenant",
        status="SUCCEEDED", error_code=None, correlation={}, dimensions={},
        measurements=(MetricMeasurement("value", 1, 3),),
    )


@pytest_asyncio.fixture(params=("memory", "sqlite", "sql"))
async def retention_store(
    request: pytest.FixtureRequest, tmp_path: Path,
) -> AsyncIterator[MetricStore]:
    if request.param == "memory":
        yield InMemoryMetricStore()
        return
    path = tmp_path / "retention.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    try:
        await provision_metrics_database(engine)
        yield SQLiteMetricStore(path) if request.param == "sqlite" else SqlMetricStore(engine)
    finally:
        await engine.dispose()


async def _set_fixture_created_at(
    store: MetricStore,
    namespace: str,
    observations: tuple[Observation, ...],
    *,
    created_at: datetime | None = None,
) -> None:
    """Backdate isolated fixtures independently of the actual writer clock."""
    if isinstance(store, InMemoryMetricStore):
        for observation in observations:
            key = (namespace, observation.observation_id)
            store._observations[key] = replace(
                store._observations[key], created_at=created_at or observation.occurred_at,
            )
        return
    if isinstance(store, SQLiteMetricStore):
        async with store._store() as sql_store:
            await _set_fixture_created_at(sql_store, namespace, observations, created_at=created_at)
        return
    assert isinstance(store, SqlMetricStore)
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    groups: dict[datetime, list[str]] = {}
    for observation in observations:
        groups.setdefault(created_at or observation.occurred_at, []).append(observation.observation_id)
    async with store._context.engine.begin() as connection:
        for timestamp, identities in groups.items():
            await connection.execute(update(table).where(
                table.c.namespace == namespace, table.c.observation_id.in_(identities),
            ).values(created_at=timestamp))


async def _record_fixture(
    metrics: Metrics, observations: tuple[Observation, ...], *, created_at: datetime | None = None,
) -> None:
    await metrics.record_observations(observations)
    await _set_fixture_created_at(metrics._store, metrics.namespace, observations, created_at=created_at)


async def _assert_retention(metrics: Metrics) -> None:
    old, active, late = (_observation("old"), _observation("active", occurred_at=_BEFORE),
                         _observation("late"))
    await _record_fixture(metrics, (old, active))
    assert await metrics.prune(before=_BEFORE) == 1
    assert await metrics.prune(before=_BEFORE) == 0
    assert await metrics.get_observation("old") is None
    assert await metrics.get_observation("active") == active
    await metrics.record_observations((active,))
    # Existing identities inside the retained window still protect atomic batches.
    fresh = _observation("fresh")
    with pytest.raises(AIError) as conflict:
        await metrics.record_observations((fresh, replace(active, status="FAILED")))
    assert conflict.value.code is ErrorCode.STORAGE_CONFLICT
    assert await metrics.get_observation("fresh") is None
    await metrics.record_observations((late,))
    # Historical event time no longer determines storage retention.
    assert await metrics.prune(before=_BEFORE) == 0
    assert await metrics.get_observation("late") == late
    await _set_fixture_created_at(metrics._store, metrics.namespace, (late,), created_at=_START)
    await metrics.record_observations((late,))
    assert await metrics.prune(before=_BEFORE) == 1
    assert await metrics.get_observation("late") is None


async def _seed_historical_receipt(engine: AsyncEngine, namespace: str, identity: str) -> None:
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    async with engine.begin() as connection:
        await connection.execute(update(table).where(
            table.c.namespace == namespace,
            table.c.observation_id == identity,
        ).values(
            pruned_at=_BEFORE, active_occurred_at=None, payload_json=None,
        ))


@pytest.mark.asyncio
async def test_unbounded_prune_keeps_host_store_call_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryMetricStore()
    prune = store.prune_observations

    async def prune_observations(namespace: str, *, before: datetime) -> int:
        return await prune(namespace, before=before)

    monkeypatch.setattr(store, "prune_observations", prune_observations)
    await _assert_retention(Metrics.from_store(store, namespace="host-retention"))


@pytest.mark.asyncio
async def test_retention_preserves_identity_and_atomic_batch_contract(retention_store: MetricStore) -> None:
    metrics = Metrics.from_store(retention_store, namespace="retention")
    await _assert_retention(metrics)
    other = Metrics.from_store(retention_store, namespace="other")
    await _record_fixture(other, (_observation("old"),))
    assert await other.get_observation("old") == _observation("old")
    page = await retention_store.scan_observations(
        "retention", "app.retention", _START, _END, cursor=None, limit=1,
    )
    assert [item.observation_id for item in page.items] == ["active"]
    assert page.next_cursor is None


@pytest.mark.asyncio
async def test_prune_removes_expired_records_in_bounded_namespace_batches(
    retention_store: MetricStore, tmp_path: Path,
) -> None:
    metrics = Metrics.from_store(retention_store, namespace="retention")
    other = Metrics.from_store(retention_store, namespace="other")
    old = tuple(_observation(f"{index:03}") for index in range(260))
    keep = _observation("keep", occurred_at=_BEFORE)
    await _record_fixture(metrics, (old[0], keep))
    path = tmp_path / "retention.db"
    if path.exists():
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
        try:
            await _seed_historical_receipt(engine, "retention", "000")
        finally:
            await engine.dispose()
    await _record_fixture(metrics, tuple(reversed(old[4:])))
    await _record_fixture(metrics, tuple(reversed(old[1:4])))
    await _record_fixture(other, (old[0], old[-1]))
    assert await metrics.prune(before=_BEFORE, max_rows=257) == 257
    remaining = await retention_store.scan_observations(
        "retention", "app.retention", _START, _END, cursor=None, limit=5,
    )
    assert len(remaining.items) == 4
    assert keep in remaining.items
    assert remaining.next_cursor is None
    resumed = Metrics.from_store(retention_store, namespace="retention")
    assert await resumed.prune(before=_BEFORE, max_rows=257) == 3
    assert await resumed.prune(before=_BEFORE, max_rows=257) == 0
    assert await resumed.get_observation("259") is None
    assert await resumed.get_observation("keep") == keep
    assert await other.get_observation("000") == old[0]
    assert await other.get_observation("259") == old[-1]
    if path.exists():
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
        try:
            table = build_metrics_sql_metadata().tables["ai_metric_observations"]
            async with engine.connect() as connection:
                rows = (await connection.execute(select(
                    table.c.namespace, table.c.observation_id,
                ).order_by(table.c.namespace, table.c.observation_id))).all()
            assert rows == [("other", "000"), ("other", "259"), ("retention", "keep")]
        finally:
            await engine.dispose()


@pytest.mark.asyncio
async def test_store_wide_prune_cleans_retired_namespaces_in_bounded_batches(
    retention_store: MetricStore, tmp_path: Path,
) -> None:
    maintenance = Metrics.from_store(retention_store, namespace="maintenance")
    retired = [Metrics.from_store(retention_store, namespace=name)
               for name in ("retired-a", "retired-b")]
    observations = tuple(_observation(f"{index:03}") for index in range(130))
    keep = _observation("keep", occurred_at=_BEFORE)
    for metrics in retired:
        await _record_fixture(metrics, (*observations, keep))
    path = tmp_path / "retention.db"
    if path.exists():
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
        try:
            await _seed_historical_receipt(engine, "retired-a", "000")
        finally:
            await engine.dispose()
    assert await maintenance.prune(before=_BEFORE) == 0
    assert await maintenance.prune(before=_BEFORE, max_rows=257, all_namespaces=True) == 257
    assert await maintenance.prune(before=_BEFORE, max_rows=257, all_namespaces=True) == 3
    assert await maintenance.prune(before=_BEFORE, all_namespaces=True) == 0
    for metrics in retired:
        assert await metrics.get_observation("000") is None
        assert await metrics.get_observation("129") is None
        assert await metrics.get_observation("keep") == keep
    if path.exists():
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
        try:
            table = build_metrics_sql_metadata().tables["ai_metric_observations"]
            async with engine.connect() as connection:
                rows = (await connection.execute(select(
                    table.c.namespace, table.c.observation_id,
                ).order_by(table.c.namespace, table.c.observation_id))).all()
            assert rows == [("retired-a", "keep"), ("retired-b", "keep")]
        finally:
            await engine.dispose()


@pytest.mark.asyncio
async def test_store_wide_prune_does_not_decode_expired_payloads(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'global-prune.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    first = Metrics.sql(engine, namespace="a")
    second = Metrics.sql(engine, namespace="b")
    old = tuple(_observation(f"{index:03}") for index in range(256))
    try:
        await provision_metrics_database(engine)
        await _record_fixture(first, old)
        await _record_fixture(second, (_observation("000"),))
        async with engine.begin() as connection:
            await connection.execute(update(table).where(table.c.namespace == "b").values(
                payload_digest="0" * 64,
            ))
        with pytest.raises(AIError) as error:
            await second.get_observation("000")
        assert error.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert await first.prune(before=_BEFORE, all_namespaces=True) == 257
        async with engine.connect() as connection:
            rows = (await connection.execute(select(table.c.id))).all()
        assert not rows
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_prune_rejects_invalid_batch_limit_and_naive_cutoff() -> None:
    metrics = Metrics.from_store(InMemoryMetricStore(), namespace="retention")
    await metrics.record_observations((_observation("a"),))
    for before, limit in ((_BEFORE, 0), (_BEFORE, -1), (_BEFORE, True), (_BEFORE.replace(tzinfo=None), 1)):
        with pytest.raises(AIError) as error:
            await metrics.prune(before=before, max_rows=limit)
        assert error.value.code is ErrorCode.REQUEST_FIELD_INVALID
    with pytest.raises(AIError) as rejected:
        await metrics.prune(before=_BEFORE, all_namespaces="true")  # type: ignore[arg-type]
    assert rejected.value.code is ErrorCode.REQUEST_FIELD_INVALID
    assert await metrics.get_observation("a") == _observation("a")


@pytest.mark.asyncio
async def test_store_wide_prune_prioritizes_earliest_persistence(
    retention_store: MetricStore,
) -> None:
    first = Metrics.from_store(retention_store, namespace="a")
    second = Metrics.from_store(retention_store, namespace="z")
    newer = _observation("same", occurred_at=_START - timedelta(days=1))
    older = _observation("same", occurred_at=_START)
    await _record_fixture(first, (newer,), created_at=_START)
    await _record_fixture(second, (older,), created_at=_START - timedelta(days=1))
    assert await first.prune(before=_BEFORE, max_rows=1, all_namespaces=True) == 1
    assert await second.get_observation("same") is None
    assert await first.get_observation("same") == newer


@pytest.mark.asyncio
async def test_store_wide_prune_uses_creation_range_index(tmp_path: Path) -> None:
    from sqlalchemy import event

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'prune-index.db'}")
    candidates = []

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def capture(connection, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith(("SELECT", "DELETE")) and "ai_metric_observations" in statement:
            candidates.append((statement, parameters))

    try:
        await provision_metrics_database(engine)
        for namespace in ("a", "z"):
            metrics = Metrics.sql(engine, namespace=namespace)
            await _record_fixture(metrics, tuple(_observation(str(i)) for i in range(150)))
            for offset in (0, 150):
                await _record_fixture(metrics, tuple(
                    _observation(f"current-{i}", occurred_at=_BEFORE)
                    for i in range(offset, offset + 150)
                ))
        maintenance = Metrics.sql(engine)
        candidates.clear()
        assert await maintenance.prune(before=_BEFORE, max_rows=257, all_namespaces=True) == 257
        assert len(candidates) == 1
        assert candidates[0][0].lstrip().upper().startswith("DELETE")
        assert "payload_json" not in candidates[0][0]
        assert "payload_digest" not in candidates[0][0]
        for statement, parameters in list(candidates):
            async with engine.connect() as connection:
                plan = (await connection.exec_driver_sql(
                    "EXPLAIN QUERY PLAN " + statement, parameters
                )).all()
            assert any("SEARCH" in row[3] and "created_at" in row[3] for row in plan), plan
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("all_namespaces", (False, True))
async def test_mysql_prune_uses_one_ordered_delete(monkeypatch, all_namespaces: bool) -> None:
    from types import SimpleNamespace
    from sqlalchemy.dialects import mysql

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    store = SqlMetricStore(engine)
    statements = []

    async def execute(statement):
        statements.append(statement.compile(dialect=mysql.dialect()))
        return SimpleNamespace(rowcount=2048)

    async def initialize(**kwargs):
        pass

    async def run_statement(awaitable):
        return await awaitable

    async def run_mutation(callback, **kwargs):
        return await callback(SimpleNamespace(execute=execute))

    monkeypatch.setattr(store, "_context", SimpleNamespace(
        dialect=SimpleNamespace(name="mysql"),
        initialize=initialize, run_statement=run_statement, run_mutation=run_mutation,
    ))
    try:
        metrics = Metrics.from_store(store, namespace="retention")
        assert await metrics.prune(before=_BEFORE, max_rows=2048, all_namespaces=all_namespaces) == 2048
        assert len(statements) == 1
        compiled = statements[0]
        scope = "" if all_namespaces else " AND namespace = %s"
        assert str(compiled) == (
            "DELETE FROM ai_metric_observations WHERE created_at < %s"
            + scope + " ORDER BY created_at, id LIMIT %s"
        )
        assert compiled.params == {
            "before": _BEFORE.replace(tzinfo=None), "max_rows": 2048,
            **({} if all_namespaces else {"namespace": "retention"}),
        }
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_server_bounded_prune_deletes_only_eligible_rows(
    server_metrics: tuple[Metrics, AsyncEngine, AsyncEngine],
) -> None:
    from sqlalchemy import event

    metrics, engine, _ = server_metrics
    second = Metrics.sql(engine, namespace="retention-other")
    await _record_fixture(metrics, (_observation("old-a"), _observation("old-b")))
    await _record_fixture(second, (_observation("other"),))
    await _record_fixture(metrics, (_observation("keep", occurred_at=_BEFORE),))
    statements = []

    def capture(connection, cursor, statement, parameters, context, executemany):
        if "ai_metric_observations" in statement:
            statements.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", capture)
    try:
        assert await metrics.prune(before=_BEFORE, max_rows=1) == 1
        assert await metrics.prune(before=_BEFORE, max_rows=2, all_namespaces=True) == 2
        assert len(statements) == 2
        assert all(statement.lstrip().upper().startswith("DELETE") for statement in statements)
        assert all("payload_json" not in statement for statement in statements)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture)
    assert await metrics.get_observation("keep") is not None
    assert await metrics.get_observation("old-a") is None
    assert await metrics.get_observation("old-b") is None
    assert await second.get_observation("other") is None


@pytest.mark.asyncio
async def test_bounded_prune_rolls_back_if_a_delete_fails(tmp_path: Path) -> None:
    from sqlalchemy.exc import IntegrityError

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'prune-rollback.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    metrics = Metrics.sql(engine, namespace="retention")
    old = tuple(_observation(f"{index:03}") for index in range(257))
    try:
        await provision_metrics_database(engine)
        await _record_fixture(metrics, old[:256])
        await _record_fixture(metrics, old[256:])
        async with engine.begin() as connection:
            await connection.execute(text(
                "CREATE TRIGGER simulated_failure BEFORE DELETE ON ai_metric_observations "
                "WHEN OLD.observation_id = '256' BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"
            ))
        with pytest.raises(IntegrityError):
            await metrics.prune(before=_BEFORE, max_rows=257)
        async with engine.connect() as connection:
            rows = (await connection.execute(select(table.c.observation_id))).scalars().all()
        assert len(rows) == 257
        assert await metrics.get_observation("000") == old[0]
        async with engine.begin() as connection:
            await connection.execute(text("DROP TRIGGER simulated_failure"))
        assert await metrics.prune(before=_BEFORE, max_rows=257) == 257
    finally:
        await engine.dispose()


async def _assert_namespace_partitions(store: MetricStore) -> None:
    namespaces = ("A", "a", "é", "e\u0301", "测" * 21 + "a", "😀" * 16,
                  "n" * 63 + "a", "n" * 63 + "b")
    for namespace in ("n" * 65, "测" * 21 + "ab", "😀" * 16 + "a"):
        with pytest.raises(AIError) as rejected:
            Metrics.from_store(store, namespace=namespace)
        assert rejected.value.code is ErrorCode.REQUEST_FIELD_INVALID
    definition = MetricDefinition(
        name="partition", revision=1, observation_kind="app.retention",
        source=MetricSource.observation_count(), metric_type=MetricType.COUNTER,
        unit="1", default_aggregation=MetricAggregation.COUNT,
    )
    observation = _observation("😀" * 32)
    for index, namespace in enumerate(namespaces):
        metrics = Metrics.from_store(store, namespace=namespace)
        await metrics.define(replace(definition, unit=str(index)))
        await _record_fixture(metrics, (replace(observation, status=str(index)),))
    for index, namespace in enumerate(namespaces):
        metrics = Metrics.from_store(store, namespace=namespace)
        expected = replace(definition, unit=str(index))
        assert await store.get_definition(namespace, definition.name, 1) == expected
        assert await store.latest_definition(namespace, definition.name) == expected
        assert await metrics.define(expected) == expected
        assert await metrics.get_observation(observation.observation_id) == replace(
            observation, status=str(index),
        )
        result = await metrics.query(MetricQuery(
            definition.name, MetricWindow.between(_START, _END),
        ))
        assert result.points[0].value == 1
        page = await store.scan_observations(
            namespace, observation.kind, _START, _END, cursor=None, limit=1,
        )
        assert page.items == (replace(observation, status=str(index)),)
    assert await store.prune_observations(namespaces[-1], before=_BEFORE) == 1
    assert await store.get_observation(namespaces[-1], observation.observation_id) is None
    assert await store.get_observation(namespaces[-2], observation.observation_id) == replace(
        observation, status=str(len(namespaces) - 2),
    )


@pytest.mark.asyncio
async def test_namespace_partitions_preserve_exact_unicode_and_full_length(
    retention_store: MetricStore,
) -> None:
    await _assert_namespace_partitions(retention_store)


@pytest.mark.asyncio
async def test_server_namespace_partitions_preserve_exact_unicode_and_full_length(
    server_metrics: tuple[Metrics, AsyncEngine, AsyncEngine],
) -> None:
    _, engine, _ = server_metrics
    await _assert_namespace_partitions(SqlMetricStore(engine))


@pytest.mark.asyncio
async def test_server_retention_contract(
    server_metrics: tuple[Metrics, AsyncEngine, AsyncEngine], monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics, engine, writer = server_metrics
    await _assert_retention(metrics)
    monkeypatch.setattr(_query, "_MAX_SCANNED_OBSERVATIONS", 1)
    await _assert_query_retention(Metrics.sql(engine, namespace="retention-query"))
    race = _observation("server-race")
    keep = _observation("concurrent-current", occurred_at=_BEFORE)
    await _record_fixture(metrics, (race,))
    writer_metrics = Metrics.sql(writer, namespace=metrics.namespace)
    result = await asyncio.gather(
        metrics.prune(before=_BEFORE), writer_metrics.record_observations((keep,)),
    )
    assert result == [1, None]
    assert await writer_metrics.get_observation("server-race") is None
    assert await writer_metrics.get_observation("concurrent-current") == keep


@pytest.mark.asyncio
async def test_retention_precedes_scan_limits_and_all_aggregations(
    retention_store: MetricStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = Metrics.from_store(retention_store, namespace="retention")
    monkeypatch.setattr(_query, "_MAX_SCANNED_OBSERVATIONS", 1)
    await _assert_query_retention(metrics)


async def _assert_query_retention(metrics: Metrics) -> None:
    for name, source, metric_type, aggregation in (
        ("count", MetricSource.observation_count(), MetricType.COUNTER, MetricAggregation.COUNT),
        ("value", MetricSource.measurement("value"), MetricType.DISTRIBUTION, MetricAggregation.MEAN),
    ):
        await metrics.define(MetricDefinition(
            name=name, revision=1, observation_kind="app.retention", source=source,
            metric_type=metric_type, unit="1", default_aggregation=aggregation,
        ))
    await _record_fixture(metrics, tuple(_observation(str(index)) for index in range(3)))
    assert await metrics.prune(before=_BEFORE) == 3
    await _record_fixture(metrics, (_observation("active", occurred_at=_BEFORE),))
    for name, aggregation, expected in (
        ("count", MetricAggregation.COUNT, 1), ("value", MetricAggregation.MEAN, 3),
        ("value", MetricAggregation.PERCENTILE, 3),
    ):
        result = await metrics.query(MetricQuery(
            name, MetricWindow.between(_START, _END), aggregation=aggregation,
            percentile=.95 if aggregation is MetricAggregation.PERCENTILE else None,
        ))
        assert result.points[0].sample_count == 1
        assert result.points[0].value == expected
    assert await metrics.prune(before=_END) == 1
    result = await metrics.query(MetricQuery("count", MetricWindow.between(_START, _END)))
    assert result.points[0].value == 0


@pytest.mark.asyncio
async def test_prune_does_not_remove_concurrent_unexpired_writes(retention_store: MetricStore) -> None:
    metrics = Metrics.from_store(retention_store, namespace="retention")
    old = _observation("old")
    keep = _observation("current", occurred_at=_BEFORE)
    await _record_fixture(metrics, (old,))
    result = await asyncio.gather(
        metrics.prune(before=_BEFORE), metrics.record_observations((keep,)),
    )
    assert result == [1, None]
    assert await metrics.get_observation("old") is None
    assert await metrics.get_observation("current") == keep


@pytest.mark.asyncio
async def test_sql_retains_historical_receipt_until_its_retention_cutoff(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'receipt.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    metrics = Metrics.sql(engine, namespace="retention")
    try:
        await provision_metrics_database(engine)
        await _record_fixture(metrics, (_observation("old"),))
        async with engine.connect() as connection:
            before = (await connection.execute(select(table))).mappings().one()
        await _seed_historical_receipt(engine, "retention", "old")
        async with engine.connect() as connection:
            pruned = (await connection.execute(select(table))).mappings().one()
            assert await connection.scalar(text(
                "SELECT payload_json IS NULL FROM ai_metric_observations"
            ))
        assert pruned["pruned_at"] is not None
        assert pruned["active_occurred_at"] is None
        for field in ("namespace", "observation_id",
                      "payload_digest", "kind", "occurred_at"):
            assert pruned[field] == before[field]
        assert await metrics.prune(before=_START) == 0
        async with engine.connect() as connection:
            assert (await connection.execute(select(table))).mappings().one() == pruned
        reopened = Metrics.sqlite(tmp_path / "receipt.db", namespace="retention")
        with pytest.raises(AIError) as caught:
            await reopened.record_observations((_observation("old"),))
        assert caught.value.safe_details == {"reason": _REASON}
        with pytest.raises(AIError) as conflicting:
            await reopened.record_observations((replace(_observation("old"), status="FAILED"),))
        assert conflicting.value.code is ErrorCode.STORAGE_CONFLICT
        assert conflicting.value.safe_details.get("reason") != _REASON
        fresh = _observation("fresh", occurred_at=_END)
        with pytest.raises(AIError) as batch:
            await reopened.record_observations((fresh, _observation("old")))
        assert batch.value.safe_details == {"reason": _REASON}
        assert await reopened.get_observation("fresh") is None
        assert await reopened.prune(before=_END) == 1
        async with engine.connect() as connection:
            assert (await connection.execute(select(table))).mappings().all() == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ("namespace", "identity", "digest", "time", "projection", "payload", "json"))
async def test_prune_does_not_require_valid_expired_payload(tmp_path: Path, damage: str) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'corrupt.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    metrics = Metrics.sql(engine, namespace="retention")
    try:
        await provision_metrics_database(engine)
        await _record_fixture(metrics, (_observation("old"),))
        values = {
            "namespace": {"namespace": "other"}, "identity": {"observation_id": "other"},
            "digest": {"payload_digest": "0" * 64}, "time": {"occurred_at": _START + timedelta(microseconds=1)},
            "projection": {"active_occurred_at": _START - timedelta(microseconds=1)},
            "payload": {"payload_json": None},
        }
        async with engine.begin() as connection:
            if damage == "json":
                raw = await connection.scalar(text("SELECT payload_json FROM ai_metric_observations"))
                await connection.execute(text("UPDATE ai_metric_observations SET payload_json = :value"),
                                         {"value": raw[:-1] + ', "version":1}'})
            else:
                await connection.execute(update(table).values(**values[damage]))
        if damage == "namespace":
            assert await metrics.prune(before=_BEFORE) == 0
            metrics = Metrics.sql(engine, namespace="other")
        # Retention only considers stored scope and creation time.
        assert await metrics.prune(before=_BEFORE) == 1
        async with engine.connect() as connection:
            assert (await connection.execute(select(table.c.id))).all() == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_unbounded_prune_is_one_atomic_mutation(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'paged.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    metrics = Metrics.sql(engine, namespace="retention")
    observations = tuple(_observation(str(index), occurred_at=_START + timedelta(microseconds=index))
                         for index in range(260))
    try:
        await provision_metrics_database(engine)
        await _record_fixture(metrics, observations[:256])
        await _record_fixture(metrics, observations[256:])
        from sqlalchemy.exc import IntegrityError

        async with engine.begin() as connection:
            await connection.execute(text(
                "CREATE TRIGGER simulated_failure BEFORE DELETE ON ai_metric_observations "
                "WHEN OLD.observation_id = '259' BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"
            ))
        with pytest.raises(IntegrityError):
            await metrics.prune(before=_BEFORE)
        assert await metrics.get_observation("0") == observations[0]
        async with engine.connect() as connection:
            assert len((await connection.execute(select(table.c.id))).all()) == 260
        async with engine.begin() as connection:
            await connection.execute(text("DROP TRIGGER simulated_failure"))
        assert await metrics.prune(before=_BEFORE) == 260
        assert await metrics.prune(before=_BEFORE) == 0
        assert await metrics.get_observation("259") is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ("kind", "time", "projection", "payload"))
async def test_invalid_tombstone_is_not_exact_pruned_proof(tmp_path: Path, damage: str) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'invalid-receipt.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    metrics = Metrics.sql(engine, namespace="retention")
    observation = _observation("old")
    try:
        await provision_metrics_database(engine)
        await metrics.record_observations((observation,))
        await _seed_historical_receipt(engine, "retention", "old")
        values = {
            "kind": {"kind": "app.other"}, "time": {"occurred_at": _BEFORE},
            "projection": {"active_occurred_at": _START}, "payload": {"payload_json": {}},
        }
        async with engine.begin() as connection:
            await connection.execute(update(table).values(**values[damage]))
        with pytest.raises(AIError) as caught:
            await metrics.record_observations((observation,))
        assert caught.value.code is ErrorCode.STORAGE_INTEGRITY_ERROR
        assert caught.value.safe_details.get("reason") != _REASON
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("column", ("namespace", "observation_id"))
async def test_renamed_tombstone_does_not_own_original_identity(tmp_path: Path, column: str) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'renamed-receipt.db'}")
    table = build_metrics_sql_metadata().tables["ai_metric_observations"]
    metrics = Metrics.sql(engine, namespace="retention")
    observation = _observation("old")
    try:
        await provision_metrics_database(engine)
        await metrics.record_observations((observation,))
        await _seed_historical_receipt(engine, "retention", "old")
        async with engine.begin() as connection:
            await connection.execute(update(table).values({column: "other"}))
            renamed = (await connection.execute(select(table))).mappings().one()
        assert await metrics.get_observation("old") is None
        await metrics.record_observations((observation,))
        assert await metrics.get_observation("old") == observation
        async with engine.connect() as connection:
            assert (await connection.execute(
                select(table).where(table.c.id == renamed["id"])
            )).mappings().one() == renamed
        moved_metrics = Metrics.sql(engine, namespace=renamed["namespace"])
        with pytest.raises(AIError) as caught:
            await moved_metrics.record_observations((replace(
                observation, observation_id=renamed["observation_id"],
            ),))
        assert caught.value.code is ErrorCode.STORAGE_CONFLICT
        assert caught.value.safe_details.get("reason") != _REASON
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_unknown_commit_reconciles_retained_identity() -> None:
    class UnknownCommitStore(InMemoryMetricStore):
        unknown = True

        async def put_observations(self, namespace: str, observations: tuple[Observation, ...]) -> None:
            await super().put_observations(namespace, observations)
            if self.unknown:
                self.unknown = False
                raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})

    metrics = Metrics.from_store(UnknownCommitStore(), namespace="retention")
    await metrics.record_observations((_observation("old"),))
    assert await metrics.get_observation("old") == _observation("old")


@pytest.mark.asyncio
async def test_unconfirmed_rollback_does_not_expose_pruned_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.ext.asyncio import AsyncSessionTransaction

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'unknown.db'}")
    store = SqlMetricStore(engine)
    observation = _observation("old")
    original = AsyncSessionTransaction.__aexit__

    async def rollback_unknown(self: AsyncSessionTransaction, *args: object) -> None:
        await original(self, *args)
        if args[0] is not None:
            raise AIError(ErrorCode.STORAGE_COMMIT_UNKNOWN, safe_details={"phase": "fault_injection"})

    try:
        await provision_metrics_database(engine)
        await store.put_observations("retention", (observation,))
        await _seed_historical_receipt(engine, "retention", "old")
        monkeypatch.setattr(AsyncSessionTransaction, "__aexit__", rollback_unknown)
        with pytest.raises(AIError) as caught:
            await store.put_observations("retention", (observation,))
        assert caught.value.code is ErrorCode.STORAGE_COMMIT_UNKNOWN
        assert caught.value.safe_details.get("reason") != _REASON
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_observation_ids_order_ties_and_remain_namespace_scoped(
    retention_store: MetricStore,
) -> None:
    identities = ("é", "a|b", "Z", "中", "a", "A")
    observations = tuple(_observation(identity) for identity in identities)
    await retention_store.put_observations("first", observations)
    await _set_fixture_created_at(retention_store, "first", observations)
    await retention_store.put_observations("second", (
        replace(observations[0], status="FAILED"),
    ))
    await retention_store.put_observations("first", observations)
    assert await retention_store.get_observation("first", "é") == observations[0]
    assert (await retention_store.get_observation("second", "é")).status == "FAILED"
    with pytest.raises(AIError, match="STORAGE_CONFLICT"):
        await retention_store.put_observations("first", (
            replace(observations[0], status="FAILED"),
        ))
    cursor = None
    scanned = []
    while True:
        page = await retention_store.scan_observations(
            "first", "app.retention", _START, _END, cursor=cursor, limit=1,
        )
        scanned.extend(item.observation_id for item in page.items)
        cursor = page.next_cursor
        if cursor is None:
            break
    assert scanned == sorted(identities)
    assert await retention_store.prune_observations("first", before=_BEFORE) == len(identities)
    assert (await retention_store.get_observation("second", "é")).status == "FAILED"


@pytest.mark.asyncio
async def test_observation_pages_keep_timestamp_ties_across_cursor(retention_store: MetricStore) -> None:
    metrics = Metrics.from_store(retention_store, namespace="ordered")
    tie = _START + timedelta(microseconds=2)
    await _record_fixture(metrics, (
        _observation("same-z", occurred_at=tie),
        _observation("end-exclusive", occurred_at=_END),
        _observation("old", occurred_at=_START),
        _observation("new", occurred_at=tie + timedelta(microseconds=1)),
        _observation("same-a", occurred_at=tie),
        _observation("same-m", occurred_at=tie),
    ))
    await metrics.prune(before=tie)
    first = await retention_store.scan_observations(
        "ordered", "app.retention", _START, _END, cursor=None, limit=2,
    )
    assert [item.observation_id for item in first.items] == ["same-a", "same-m"]
    assert first.next_cursor is not None
    second = await retention_store.scan_observations(
        "ordered", "app.retention", _START, _END, cursor=first.next_cursor, limit=2,
    )
    assert [item.observation_id for item in second.items] == ["same-z", "new"]
    assert second.next_cursor is None
