# Metrics retention and replay

`Metrics.prune(before=...)` removes the payload of each active observation before
that UTC timestamp. It retains the original namespace, observation ID, payload
digest, kind and occurrence time in the same unique row. `pruned_at` is the first
backend pruning time; a second prune neither counts nor refreshes that receipt.
Memory, path-backed SQLite and SQL share this contract.

Reads, pagination, scan limits and SQL aggregations omit pruned observations.
The nullable `active_occurred_at` column is a derived query index projection, not
an independent deletion fact. Active records require a valid payload and an
active time matching their occurrence time. Pruned records require both fields
to be SQL NULL. Prune validates the full active envelope and its projections
before destroying payloads, within one transaction even when candidates are
read in bounded pages.

## Bounded maintenance

Pass a positive `max_rows` to limit the candidates processed by a single
transaction, for example `await metrics.prune(before=cutoff, max_rows=256)`.
Keep the cutoff fixed and repeat until a call returns zero. Previously pruned
rows are not selected again; run one maintenance caller per namespace if you
use a zero count to detect completion. Late arrivals can become eligible on
subsequent passes. Omitting the limit keeps the whole-call atomic contract.

A zero result covers **only the namespace of that Metrics instance**, not the
table. For deployments with short-lived namespaces, a maintenance job that
only visits currently configured writers can miss old datasets. Compare its
approved namespace list with eligible rows from a read-only replica snapshot
or restored copy. Use disjoint, bounded primary-key ranges within the same
snapshot; check `EXPLAIN` before widening them. This query skips JSON and
uses the same exclusive UTC cutoff as prune:

```sql
SELECT namespace, COUNT(*) AS eligible_active
FROM ai_metric_observations
WHERE id > :after_id AND id <= :through_id AND active_occurred_at < :cutoff
GROUP BY namespace
```

Sum counts by namespace across the ranges. Discovering a namespace is not
authorization to prune it: match it to its owner and policy, including explicit
business datasets. Check the same cutoff again on a later pass to catch late
arrivals. The inventory does not change the retention or replay contract.

Pruning removes queryable detail and is not a file-space reclamation command.
A backend may reuse freed pages without returning disk space to the OS. Before
any physical rebuild, verify the approved retention cutoff, backups, available
temporary disk, replication impact and operational rollback. Do not drop replay
receipts as a substitute for physical compaction.

## Measure before changing retention

Start with two separate measures on the same read-only replica snapshot or
restored copy. **New durable identities** measure write growth;
**retained inventory** measures what currently occupies space.

For arrivals, start with a short half-open range of the indexed `created_at`
column. This count does not read JSON. Check the target server's `EXPLAIN`
before widening the time range.

```sql
SELECT DATE(created_at) AS writer_day, kind, COUNT(*) AS new_id_count
FROM ai_metric_observations
WHERE created_at >= :start_writer_time AND created_at < :end_writer_time
GROUP BY DATE(created_at), kind;
```

On MySQL, `created_at` is a zone-naive `DATETIME` populated by the writer
session's `CURRENT_TIMESTAMP` default. Confirm the writer time zone for the
entire window before interpreting or naming the buckets as UTC. Mixed or
unknown historical writer zones do not support exact UTC-day attribution.
A reporting session time zone does not reinterpret existing `DATETIME`
values. Compare windows with comparable execution/tool volume and account for
a backlog; the counts are new *persisted identities that are still present*,
not attempted writes, duplicate deliveries or original payload bytes.
Use separate producer counters to measure publish attempts and outcomes.

On MySQL, capture allocated data and secondary index bytes separately (these
are engine estimates). For a logical breakdown, use the bounded inventory query against
a read replica or restored snapshot, with bounded ID ranges. Sum disjoint
ranges from the same snapshot. Do not run an unbounded JSON scan on a busy
primary.

```sql
SELECT DATA_LENGTH AS data_bytes, INDEX_LENGTH AS index_bytes,
       DATA_FREE AS reported_free_bytes
FROM information_schema.TABLES
WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'ai_metric_observations';

SELECT kind, DATE(occurred_at) AS utc_day, pruned_at IS NOT NULL AS pruned,
       COUNT(*) AS observations,
       SUM(COALESCE(JSON_STORAGE_SIZE(payload_json), 0)) AS json_bytes
FROM ai_metric_observations
WHERE id > :after_id AND id <= :through_id
GROUP BY kind, utc_day, pruned;
```

This query groups **current retained inventory** by event occurrence in UTC.
Late arrivals can contribute to old event days, and pruned payloads do not
reveal the bytes originally written. Do not use this breakdown as daily arrivals.

`JSON_STORAGE_SIZE()` (MySQL 5.7.22+) measures binary JSON, not serialized
text, clustered rows, secondary indexes, or filesystem bytes. Compare kind/day
slices to locate the dominant cost. Use disjoint primary-key ranges and verify
the range access with `EXPLAIN`. A high-water ID alone does not freeze concurrent
changes; use a consistent read-only snapshot. Use a restored copy if collecting
the ranges would keep a replica snapshot open for too long.

### Attribute repeated context within the largest slices

After the inventory identifies a dominant kind and event window, compare the
size of the stored document with the size of its correlation and dimension
objects. Keep the same snapshot, row ranges and UTC event window; use the same
approved replica or restored copy. The two layouts use the same field paths.

```sql
SELECT kind, COUNT(*) AS active_observations,
       SUM(JSON_STORAGE_SIZE(payload_json)) AS document_bytes,
       SUM(COALESCE(JSON_STORAGE_SIZE(JSON_EXTRACT(
           payload_json, '$.observation.correlation')), 0)) AS correlation_object_bytes,
       SUM(COALESCE(JSON_STORAGE_SIZE(JSON_EXTRACT(
           payload_json, '$.observation.dimensions')), 0)) AS dimension_object_bytes
FROM ai_metric_observations
WHERE id > :after_id AND id <= :through_id
  AND kind = :kind AND pruned_at IS NULL AND payload_json IS NOT NULL
  AND occurred_at >= :start_utc AND occurred_at < :end_utc
GROUP BY kind;
```

Size from an extracted object is its independent binary representation,
not the exact byte contribution inside the stored document. Do not add
these sizes to the document total or treat their sum as reclaimable
tablespace. Missing paths contribute zero; an existing empty object has
representation overhead. Use the counts and sizes to distinguish extra
observations from heavier observations. Before dropping any producer context,
verify that no relevant query, grouping filter, or operator needs those fields.
Do not change correlation data on existing IDs to shrink them.

InnoDB's `DATA_FREE` can describe shared tablespace capacity, not bytes that this
table can return to the filesystem. Check the existing table's actual
tablespace ownership; the global file-per-table default does not prove how
that table was created. On MySQL 5.7 an operator with existing access can inspect
`INNODB_SYS_TABLES.SPACE_TYPE` and the matching `INNODB_SYS_TABLESPACES` size
fields. Measure reclaimed bytes after a rebuild on a copy rather than
assuming they equal the number of bytes removed from JSON.

## Exact replay proof

An original-ID replay never reactivates a receipt. Different payloads always
raise `STORAGE_CONFLICT`. A matching payload for a validated pruned identity
raises:

```python
AIError(
    ErrorCode.STORAGE_CONFLICT,
    retryable=False,
    safe_details={"reason": "metric_observation_pruned"},
)
```

Only a **single-item call with the original namespace, ID and payload** can use
that exact reason as a source-confirmed deletion proof. `get_observation() is
None`, generic conflicts, non-retryable failures and a whole-batch pruned error
are not per-item proofs. Explicit writes still fail; pruning is not reported as
a newly successful write. Unknown commit/rollback outcomes must not be relabeled
as that proof. The facade may retry an unknown original write after readback;
a later confirmed pruned error does not prove the earlier attempt rolled back.

Batches remain atomic. A pruned or conflicting item rolls back other new items
in that mutation. Consumers settle each original ID separately after a failed
batch and acknowledge only their contiguous proven-safe prefix. This source
contract does not impose a reliable queue on best-effort automatic metrics.

A first, never-stored late observation remains admissible. Retention is not a
permanent occurrence-time admission floor; expiration is the host's separate
policy. Receipts occupy space proportional to retained IDs. Remove receipts
only through an authorized maintenance process after every allowed producer
retry, broker replay and manual redrive window has ended. Zero lag alone does
not establish that condition. There is no automatic receipt GC.

## SQL schema

Provision the current schema explicitly with `build_metrics_sql_metadata()` or
`migrations/init_schema.sql`. Runtime does not create or migrate these tables.
There is no committed older Metrics schema or data format to migrate.

Definition identity is the full `(namespace, metric_name, revision)` tuple.
Observation identity is the full `(namespace, observation_id)` tuple. Namespace
and observation ID retain their existing limits of 64 and 128 UTF-8 bytes.
MySQL uses `utf8mb4_bin`; PostgreSQL uses `C` for the namespace and observation
ID; SQLite uses its binary text comparison. No namespace or observation ID hash
is stored, calculated or used as a second identity.

The unique and ordinary observation indexes use the complete namespace on
all backends; there is no prefix index.

`payload_digest` covers the complete canonical ObservationEnvelope before
model decoding, including namespace and observation ID. Active reads and prune
verify it against the stored payload. After pruning, it remains the content
comparison evidence for replay: the same identity and digest produce the
specific pruned conflict, while a different payload remains a normal conflict.
Changing a row's namespace or observation ID changes its storage identity; a
receipt at another key does not prove that the original key was pruned.


### SQL column-identity layout

The SQL reader also accepts an envelope whose `layout` is `column_identity`
and whose namespace, observation ID, kind, and canonical UTC occurrence time
come from the corresponding row columns. It reconstructs the full envelope
before checking the existing digest. The query fields inside the observation
object keep their original locations; the public envelope does not change.

This is reader support only: normal writes still store the full envelope.
Older readers cannot read compact rows. Upgrade all readers before enabling
a compact writer or converting rows. To roll back to an old reader, first stop
all compact writers, then expand compact rows with a compatible reader still
available and verify no compact rows remain. Reader deployment alone neither
rewrites rows nor saves disk space.
