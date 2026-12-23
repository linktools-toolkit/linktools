#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MetricStore contract."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from ..core import Page, validate_resource_id
from ..errors import AIError, ErrorCode
from ._model import (
    MetricAggregation,
    MetricDefinition,
    MetricSourceKind,
    MetricType,
    Observation,
)


_SHA256 = re.compile(r"[0-9a-f]{64}")

def _observation_pruned() -> AIError:
    return AIError(
        ErrorCode.STORAGE_CONFLICT, retryable=False,
        safe_details={"reason": "metric_observation_pruned"},
    )


def _scan_cursor(occurred_at: datetime, observation_id: str) -> str:
    try:
        validate_resource_id(observation_id)
    except (AIError, TypeError, ValueError) as error:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "observation_scan_cursor", "reason": "cursor_observation_id_invalid"},
        ) from error
    if occurred_at.tzinfo is None:
        raise AIError(
            ErrorCode.STORAGE_INTEGRITY_ERROR,
            safe_details={"phase": "observation_scan_cursor", "reason": "cursor_timestamp_not_timezone_aware"},
        )
    return f"{occurred_at.astimezone(timezone.utc).isoformat()}|{observation_id}"


def _parse_scan_cursor(cursor: str) -> tuple[datetime, str]:
    if not isinstance(cursor, str) or not cursor:
        raise AIError(ErrorCode.CURSOR_INVALID)
    occurred_raw, separator, observation_id = cursor.partition("|")
    if not separator:
        raise AIError(ErrorCode.CURSOR_INVALID)
    try:
        validate_resource_id(observation_id)
        occurred_at = datetime.fromisoformat(occurred_raw)
    except (AIError, TypeError, ValueError) as error:
        raise AIError(ErrorCode.CURSOR_INVALID) from error
    if occurred_at.tzinfo is None:
        raise AIError(ErrorCode.CURSOR_INVALID)
    return occurred_at.astimezone(timezone.utc), observation_id


@dataclass(frozen=True, slots=True)
class _MetricQueryPushdownPlan:
    observation_kind: str
    source_kind: MetricSourceKind
    metric_type: MetricType
    measurement_name: str | None
    measurement_revision: int | None
    indicator_field: str | None
    indicator_values: tuple[str, ...]
    aggregation: MetricAggregation
    percentile: float | None
    start: datetime
    end: datetime
    filters: tuple[tuple[str, str], ...]
    correlation_filters: tuple[tuple[str, str | int], ...]
    group_by: tuple[str, ...]
    bucket_microseconds: int | None
    bucket_count: int
    max_scanned_observations: int
    max_extracted_samples: int
    max_groups: int
    max_result_points: int


@dataclass(frozen=True, slots=True)
class _MetricQueryPushdownRow:
    group: tuple[str | None, ...]
    bucket_index: int | None
    sample_count: int
    sample_sum: int | float | None = None
    selected_value: int | float | None = None


@dataclass(frozen=True, slots=True)
class _MetricQueryPushdownResult:
    rows: tuple[_MetricQueryPushdownRow, ...]


@runtime_checkable
class _MetricQueryPushdownStore(Protocol):
    async def _execute_metric_query(
        self,
        namespace: str,
        plan: _MetricQueryPushdownPlan,
    ) -> _MetricQueryPushdownResult | None: ...


class MetricStore(Protocol):
    """Persist Metrics facts without performing metric aggregation.

    Definition identity is ``(namespace, name, revision)``. Rewriting the same
    identity with identical semantics is idempotent; different semantics must
    fail with ``STORAGE_CONFLICT``.

    Observation identity is the namespace-scoped ``observation_id``. A batch
    write is atomic: identical replays are idempotent and any conflicting
    identity fails the whole batch with ``STORAGE_CONFLICT``.

    Pruning removes payloads but retains original identities and payload digests.
    A same-payload replay of a pruned identity fails with non-retryable
    ``STORAGE_CONFLICT`` and reason ``metric_observation_pruned``; a different
    payload always conflicts without that reason. Only a single-item original
    identity/payload call establishes an individual deletion proof. A batch
    error never establishes the outcome of its other items.

    Purge removes complete records, including pruning receipts, for the
    requested namespace strictly before an occurrence-time cutoff. The caller
    owns the retention and replay boundary; purged identities no longer provide
    a replay proof. Purge must bound each mutation by the requested row limit.

    Pruned records are excluded from all reads and query limits. Pruning counts
    only active-to-pruned transitions and does not refresh existing receipts.

    ``scan_observations`` returns only the requested namespace/kind and the
    half-open interval ``[start, end)`` in strict ascending
    ``(occurred_at, observation_id)`` order, comparing IDs by Unicode code
    point rather than locale. ``cursor`` is an opaque
    continuation token produced by the same store; ``next_cursor=None`` means
    the scan is exhausted. A page never contains more than ``limit`` items.
    """

    async def put_definition(
        self,
        namespace: str,
        definition: MetricDefinition,
    ) -> MetricDefinition: ...

    async def get_definition(
        self,
        namespace: str,
        name: str,
        revision: int,
    ) -> MetricDefinition | None: ...

    async def latest_definition(
        self,
        namespace: str,
        name: str,
    ) -> MetricDefinition | None: ...

    async def put_observations(
        self,
        namespace: str,
        observations: tuple[Observation, ...],
    ) -> None: ...

    async def get_observation(
        self,
        namespace: str,
        observation_id: str,
    ) -> Observation | None: ...

    async def scan_observations(
        self,
        namespace: str,
        kind: str,
        start: datetime,
        end: datetime,
        *,
        cursor: str | None,
        limit: int,
    ) -> Page[Observation]: ...

    async def prune_observations(
        self,
        namespace: str,
        *,
        before: datetime,
        max_rows: int | None = None,
    ) -> int: ...

    async def purge_observations(
        self,
        namespace: str,
        *,
        before: datetime,
        max_rows: int,
    ) -> int: ...


__all__ = ["MetricStore"]
