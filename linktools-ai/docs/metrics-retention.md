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

Pruning removes queryable detail and is not a file-space reclamation command.
A backend may reuse freed pages without returning disk space to the OS. Before
any physical rebuild, verify the approved retention cutoff, backups, available
temporary disk, replication impact and operational rollback. Do not drop replay
receipts as a substitute for physical compaction.

## Measure before changing retention

On MySQL, capture allocated data and secondary index bytes separately (these
are engine estimates). For a logical breakdown, run the second query against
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

JSON bytes exclude row and index storage. Compare kind/day slices to learn
whether the dominant cost comes from retained detail or many small rows. Record
the remaining storage after a rebuild on a copy rather than assuming it equals
the number of bytes removed from JSON.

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
