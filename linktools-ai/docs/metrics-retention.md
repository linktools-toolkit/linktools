# Metrics retention and replay

`Metrics.prune(before=...)` deletes complete metric observation rows within
the owning namespace whose first persistence time is strictly before the supplied
UTC cutoff,
including historical rows whose payloads were already pruned. It does not
leave an identity receipt or affect metric definitions. Memory, path-backed
SQLite and SQL share this contract.

The caller owns the retention and replay boundary. Only prune records whose
required query, investigation, hold and retry/replay windows have ended; an
operation does not create an admission floor. Late observations are retained according to when they first enter storage, not
when the measured event occurred. Replay of an existing identity does not refresh
its original creation time. Existing stored observations
continue to enforce their identity and digest contracts. Historical SQL pruning
receipts remain valid until they expire and are removed by prune.

Reads, pagination, scan limits and SQL aggregations omit historical receipts.
The nullable `active_occurred_at` column remains a derived query index
projection. Active records require a valid payload and a matching occurrence
time; legacy receipts require null payload and active time. SQL prune deletes eligible rows directly by their stored creation time and scope,
without loading or validating payloads. A deletion count is not a content-integrity
result or an identity-specific replay receipt. Reads and replay retain their
existing integrity checks. File reclamation is separate from row deletion.

## Bounded maintenance

Pass a positive `max_rows` to limit the candidates processed by a single
transaction, for example `await metrics.prune(before=cutoff, max_rows=256)`.
Keep the cutoff fixed and repeat until a call returns zero. Removed rows are
not selected again; run one maintenance caller per selected scope if you use a zero
count to detect completion. Late arrivals can become eligible on
subsequent passes. Omitting the limit keeps the whole-call atomic contract.

By default, a zero result covers **only the namespace of that Metrics instance**.
An authorized storage maintenance caller can explicitly select
`all_namespaces=True` to prune the whole metrics store without listing its
namespaces. The same cutoff and `max_rows` apply to the combined scope; a zero
result then covers the whole store at the time of that pass. Use this option
only when the caller's approved retention policy covers every namespace in
that store. Ordinary dataset-scoped callers retain their existing behavior.

SQL pruning uses the existing `created_at` audit column and its index, with
the surrogate row ID as the stable SQL tie-breaker. The in-memory store
records the first successful insertion time and preserves it on matching
replays. Equal creation-time ties have no public ordering guarantee across
backends. Pruning does not decode observations or construct deletion receipts.
The occurrence time remains the basis of metric queries, not retention.

MySQL InnoDB secondary indexes include the primary key, so the current
`ix_created_at` supports the time-first candidate order and bounded range
selection without an additional schema index. Verify actual first and
subsequent candidate query plans on the target server and representative data
distribution. MySQL uses a single-table ordered DELETE with LIMIT; SQLite and PostgreSQL
use a bounded ID subquery in a single DELETE. Neither returns payloads to
the application.
Namespace-scoped calls retain their scope filter.

Existing SQL stores do not require an index migration. Verify that
`created_at` values are UTC: the SDK SQL audit clock uses UTC on MySQL;
raw inserts using the database's `CURRENT_TIMESTAMP` default depend on the
writer session timezone. Mixed or unknown historical writer timezones require
operator reconciliation before relying on that cutoff. MySQL audit timestamps
are stored at the existing column precision. Retention compares the stored
timestamp; no schema or runtime migration is introduced.

For deployments with short-lived namespaces, a scoped maintenance job that
only visits currently configured writers can miss old datasets. Compare its
approved namespace list with eligible rows from a read-only replica snapshot
or restored copy. Use disjoint, bounded primary-key ranges within the same
snapshot; check `EXPLAIN` before widening them. This query skips JSON and
uses the same exclusive UTC creation-time cutoff as prune:

```sql
SELECT namespace, COUNT(*) AS eligible_rows
FROM ai_metric_observations
WHERE id > :after_id AND id <= :through_id AND created_at < :cutoff
GROUP BY namespace
```

Sum counts by namespace across the ranges. Discovering a namespace is not
authorization to prune it: match it to its owner and policy, including explicit
business datasets. Check the same cutoff again on a later pass to catch late
arrivals. The inventory does not change the retention or replay contract.

Pruning removes complete observation rows, not database files.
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

On MySQL, `created_at` is a zone-naive `DATETIME`. The SDK uses its UTC audit
clock; raw inserts using the database default use the writer session's
`CURRENT_TIMESTAMP`. Confirm the writer time zone for the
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

### Attribute physical storage to its tablespace

`DATA_FREE` can include capacity shared with other tables. The current global
file-per-table setting and the table's row format do not establish which
tablespace owns an existing table. The following metadata-only MySQL 5.7
check is for the ordinary, non-partitioned InnoDB metrics table on an approved
read-only replica or restored copy. The InnoDB dictionary views require
`PROCESS`; use an authorized operator's scoped export if these views are
unavailable. Do not infer ownership from missing rows or broaden permissions.

```sql
SELECT space_id, reported_table_type, reported_space_type, table_row_format,
       ownership,
       CASE WHEN ownership = 'file_per_table' THEN file_size END AS apparent_file_bytes,
       CASE WHEN ownership = 'file_per_table' THEN allocated_size END AS allocated_file_bytes
FROM (
    SELECT t.SPACE AS space_id, t.SPACE_TYPE AS reported_table_type,
           s.SPACE_TYPE AS reported_space_type, t.ROW_FORMAT AS table_row_format,
           s.FILE_SIZE AS file_size, s.ALLOCATED_SIZE AS allocated_size,
           CASE
               WHEN m.ENGINE <> 'InnoDB' OR m.ENGINE IS NULL THEN 'unknown'
               WHEN t.SPACE = 0 THEN 'system_shared'
               WHEN t.SPACE > 0 AND t.SPACE_TYPE = 'General'
                                AND s.SPACE_TYPE = 'General' THEN 'general_shared'
               WHEN t.SPACE > 0 AND t.SPACE_TYPE = 'Single'
                                AND s.SPACE_TYPE = 'Single' THEN 'file_per_table'
               ELSE 'unknown'
           END AS ownership
    FROM information_schema.TABLES AS m
    LEFT JOIN information_schema.INNODB_SYS_TABLES AS t
      ON t.NAME = CONCAT(m.TABLE_SCHEMA, '/', m.TABLE_NAME)
    LEFT JOIN information_schema.INNODB_SYS_TABLESPACES AS s ON s.SPACE = t.SPACE
    WHERE m.TABLE_SCHEMA = DATABASE() AND m.TABLE_NAME = 'ai_metric_observations'
) AS target;
```

`SPACE = 0` identifies the system tablespace even when the table's
`SPACE_TYPE` is `General`. Positive space IDs require agreeing dictionary
types here. No result, missing/contradictory metadata, or a table that does not
match as an ordinary non-partitioned InnoDB table leaves this analysis
unknown; have the operator verify the table's exact dictionary identity.
The query intentionally leaves size columns NULL outside a confirmed
file-per-table layout. This does not mean the shared tablespace is empty.

Capture server version, snapshot/check time, ownership, row format, nullable
file-size fields, and the separate table-size estimates above. Do not export
file paths, row payloads, or unrelated tables. Apparent file size can exceed
allocated size, for example with sparse files. Neither is a prediction of
space that will be returned to the filesystem. Measure before and after an
approved rebuild on an isolated copy with matching storage settings; do not
infer reclaimed disk bytes from removed JSON bytes.

MySQL 5.7 reference: [table dictionary and space IDs](https://dev.mysql.com/doc/mysql-infoschema-excerpt/5.7/en/information-schema-innodb-sys-tables-table.html)
and [tablespace dictionary and size fields](https://dev.mysql.com/doc/mysql-infoschema-excerpt/5.7/en/information-schema-innodb-sys-tablespaces-table.html).

## Historical pruning receipts

A retained historical receipt prevents reactivation of its original identity.
Different payloads for an existing identity raise `STORAGE_CONFLICT`. A
matching payload for a validated historical receipt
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
are not per-item proofs. Explicit writes to a retained receipt still fail; the
receipt is not reported as a newly successful write. Unknown commit/rollback outcomes must not be relabeled
as that proof. The facade may retry an unknown original write after readback;
a later confirmed pruned error does not prove the earlier attempt rolled back.

Batches remain atomic. A pruned or conflicting item rolls back other new items
in that mutation. Consumers settle each original ID separately after a failed
batch and acknowledge only their contiguous proven-safe prefix. This source
contract does not impose a reliable queue on best-effort automatic metrics.

A first, never-stored late observation remains admissible. Retention is not a
permanent occurrence-time admission floor; expiration is the host's separate
policy. Historical receipts occupy space proportional to retained IDs. Prune removes
those records as well as expired active observations, under the caller’s
approved retention and replay policy. No automatic receipt GC is introduced.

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
verify it against the stored payload. For historical retained receipts, it
remains the content comparison evidence for replay: the same identity and digest produce the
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
Deploying the reader alone neither rewrites rows nor saves disk space.

#### Gate an optional writer rollout

- Inventory all readers and replay writers for the target dataset, including
  workers and command-line consumers. Upgrade all of them to a compatible
  reader before any compact write or conversion. A generic passing query,
  consumer health check, or completed flush is not proof of compatibility.
- On the authorized isolated target, confirm the server and schema match the
  intended release: the InnoDB base table has JSON payload storage and
  `DATETIME(6)` for both occurrence columns. An absent or different metadata
  result blocks equivalence claims. Do not treat SQLite or driver compilation
  as server verification.
- Read a newly compact-written observation and query its exact namespace,
  kind, and occurrence window. Replay that same observation through each
  writer path. Confirm no extra durable row, unchanged digest and occurrence
  time, and no unconfirmed write or write failure. Compare logical bytes and
  physical allocation separately; matching results do not establish savings.

To roll back to a reader that cannot read compact rows, stop all compact
writers, drain outstanding deliveries and expand existing rows while compatible
readers are still deployed. Before switching readers, ensure no new compact
writes can arrive. On an approved MySQL read-only snapshot, check disjoint
bounded primary-key ranges covering the approved target table:

```sql
SELECT COUNT(*) AS compact_candidates
FROM ai_metric_observations
WHERE id > :after_id AND id <= :through_id
  AND JSON_CONTAINS_PATH(payload_json, 'one', '$.namespace') = 0
  AND JSON_TYPE(JSON_EXTRACT(payload_json, '$.layout')) = 'STRING'
  AND BINARY JSON_UNQUOTE(JSON_EXTRACT(payload_json, '$.layout'))
      = BINARY 'column_identity';
```

Require zero across the complete intended rollback scope; a check limited to a
recent window or one write namespace does not establish readiness. Count the
layout discriminator even on malformed rows so they cannot be mistaken for
safe legacy input. A full envelope with an additive `layout` field still has its
embedded namespace and is not a compact candidate. This query classifies layout
only; it neither verifies row integrity nor authorizes a change.
