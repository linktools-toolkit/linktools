# Native turn boundaries

`linktools.ai.capability.steps.AtomicStepPersistence` is the Runtime-bound
adaptation of the public PydanticAI Harness `StepPersistence`. Standalone agents
continue to use the original `StepPersistence`. The adaptation requires a
Runtime-bound store and does not maintain a second standalone tool lifecycle.

The original Agent, RunRecord, StepEvent, ContinuableSnapshot, ModelMessage and
continuation algorithm remain in use. The minimum supported versions are Harness
0.66.0 and PydanticAI 2.66.0. The module reproduces the original MIT attribution.
Upgrades require review of the native node lifecycle, list rebinding and
continuation behavior.
No durable-journal compatibility with another capability implementation is
promised.

## Prepared facts and confirmed publication

Hooks prepare facts for explicit node boundaries. They do not promise an
independently committed write and do not buffer an API with that promise.

- Registration and run-start are prepared at `before_run` and join the first
  model-ready publication. A known-new registration does not first read the
  store. A conflicting insert reads only the registration identity to distinguish
  an idempotent retry from another invocation of the single-shot run ID.
- Model hooks prepare only in-memory facts. Publication is at the public
  model wrapper's `request` or `request_stream` leaf, after capability wrappers,
  the before/prepare hooks and SDK persistent-history finalization. Wrapper
  ordering is resolved after the native CombinedCapability expands all run-level
  and dynamic capabilities, so other model wrappers execute outside the boundary wrapper. The stored context remains the SDK persistent messages,
  not request-only wire rewrites.
- A completed model event joins the response snapshot at the end of its
  ModelRequestNode. It is not deferred until the following tool preflight.
- Tool hooks do not create provisional observations, independent effects or
  finish projections. The actual leaf admission/result owner supplies these
  facts after final argument processing and authorization. Native effect reads
  project that business owner.
- A completed tool node keeps its live context in memory until the next prepared
  context boundary. Known permitted tool outcomes remain independently owned by
  the leaf effect record and are not held hostage by later user hooks.
- Completion combines the native completed event and any necessary final
  snapshot. Failure combines pending native events with the rescued live
  complete/interrupted snapshot before propagating the error.

Only confirmed commits advance local run/snapshot knowledge or emit
`SnapshotSaved`. Notification failure does not retract the committed fact.
Failed or unknown commits invalidate the relevant local read projection;
source readback belongs to the conflict/unknown path, not normal success.

The final model response checkpoint is currently distinct from terminal
publication: the SDK does not know the validated final output until it executes
the following CallToolsNode. The implementation must not silently weaken that
recovery point to meet a transaction budget.

## Output-limit correction

A Runtime-bound native run with frontier checkpoints can ask for a concise
answer once when the SDK reports an output-token limit on a complete
text/thinking response. The corrective request uses the admitted context and
completed tool returns. It exposes no business or provider-native tools; a
model attempting another function call cannot run it. Incomplete tool calls,
approval, cancellation, other model errors, and provider retries keep their
existing behavior.

The existing Step request checkpoint records the correction's dispatch intent
before transport. A restored pending correction can make its one request; a
confirmed intent without a known response does not send it again. This policy
does not bypass request budgets or prove that an uncertain provider call
completed.

## Recovering an accepted result

A fenced, independently checkpointed execution can settle an accepted result
from its paired native Step/Trace terminal source in the same SQL group. The
source carries the validated result and usage, not a reconstruction of
messages. A keyed recovery publishes the result and its recovery receipt in
one transaction. Cancellation and unknown tool effects still use their
existing settlement rules. An interrupted lifecycle, a session-owned result,
and an inner response still subject to transforming hooks or owned resource
cleanup cannot establish this terminal fact.

For executions with outer hooks, the result becomes authoritative only
after those hooks and cleanup finish and the existing Execution terminal
write commits. Agent success telemetry does not delay that write. A Task
can reuse the committed result after its producer disappears; this does not
make a crash before that write a successful completion.

## One existing SQL transaction

For ordinary tool-enabled sessions, keep Conversation, native Step and
Checkpoint tool receipts in one SQL storage group (for example, use one
`PersistenceStorage.sqlite(path)` or one `PersistenceStorage.sql(engine)`).
Enable this only for session turns with
`features.capability(SessionCapability(checkpoints=True), scope="runtime")`.
The host still supplies its explicit session authorization policy; this flag
does not grant access to sessions.
This selects the Runtime-owned Step adapter for ordinary sessions. Independent
Execution and Task use `defaults["execution"]["checkpoints"]` or an explicit native
Harness adapter; those settings do not affect ordinary Session turns.
The session owns the turn lifecycle. Step checkpoints and tool receipts join
the session's existing transaction boundaries: an external tool runs outside
the database transaction, and each receipt write shares its transaction with
the corresponding Step facts under the session's generation fence.

Optional Trace for ordinary session turns runs independently of this transaction
group. It can use another storage route and may lose observations on write failure,
overload or process exit. Neither start, stop, recovery nor terminal publication
waits for Trace storage. The original Step checkpoints and tool receipts are the
only recovery inputs besides the session turn itself; an uncertain effect is never
replayed to fill an observation gap. The optional writer retains settled
observations from the first attempt only; it does not reconstruct Trace after
cold recovery or guarantee that a cancelled attempt leaves observations.

An explicitly configured split storage group keeps its existing text-only
session modes: no tools, or one fixed approval tool. It is not a fallback for
ordinary tools. Unsupported split session profiles are rejected rather than
rerouted to another database. Independent Execution and task storage are not
changed by this ordinary-session constraint.

`SqlStepStore.prepare_step` captures original records and encodes/externalizes
messages before the transaction. `write_prepared_step(transaction, prepared)`
uses the current writable StateStore transaction's public `run_sql` operation.
It verifies the same AsyncEngine, an open SQL context and current task/scope; it does
not open or commit another transaction. Its body receipt is provisional.

The existing execution writer performs its conditional revision update,
independent execution facts and native writes in that same callback. Only after
that mutation confirms does the caller invoke `confirm_prepared_step`. Callback
failure rolls back every part, including when an inner SQL exception was caught.
This is a SQL composition operation, not a new transaction or checkpoint owner.

`RuntimeStepStore(commit_boundary=...)` delegates a complete prepared boundary
to the execution writer and returns only after confirmation. A caller-owned
native store in another context retains an explicit split-storage commit and
reconciliation path. `SqlStepStore.commit_step` is that native store's own
short transaction and cannot provide same-group execution atomicity. Original
caller-owned stores without `commit_step` publish their individual native writes
separately. A confirmed tool effect is not repeated if subsequent event storage
fails; source readback repairs the keyed event.

A user-defined StepPersistence subclass retains its original hooks and separate
native writes. It does not activate the unified event callbacks. Its lifecycle
observation writes cannot create or settle a business effect; reads project the
actual leaf operation, and explicit annotations require an already admitted
operation. Custom hook execution and native events remain observable. This is an
expensive customization path, not a claim of same-group atomic publication.

The CHECKPOINT control domain must share the Execution storage group under the
current configuration contract. Initialization rejects an independent control
group. This restriction does not prohibit an independent caller-owned native
StepStore; native snapshot storage is a separate configuration boundary.

An uncertain tool invocation preserves business `EFFECT_UNKNOWN` and writes a
native `tool_call_failed` event containing only the safe uncertainty code. When
co-located, the existing tool-fact transaction appends that event after its own
operation fence, without another execution CAS. If native writing rolls back,
the uncertainty fact is still saved and the keyed event is repaired before
reporting confirmed publication. Split stores publish the confirmed effect and
native event separately. Neither path turns uncertainty into a certain failure
or repeats the external effect. Tool events inherit the confirmed RunRecord's
lineage and metadata, with the real leaf step and conversation identity.

## Snapshot identity and retained content

A snapshot header owns its replay identity. A supplied idempotency key is scoped
to the store/run partition; an unkeyed write receives its own occurrence digest.
Pruning leaves the header as a tombstone, marks
it pruned, clears its message-count descriptor and releases its sequence root.
Readers exclude tombstones. Retrying an old key cannot restore its old content
or replace it with different content after pruning or body collection.

Retained snapshots hold an immutable sequence root, not a growing reference list.
The shared sequence forest preserves occurrence order and repetition while
reusing unchanged prefixes. Message bodies are deduplicated by their canonical
singleton-byte SHA-256. Tombstones retain no body references, so they do not become permanent
content-retention roots. The separate snapshot-key table is removed from the
current development schema and its matching reader/tests.

## Cost and reclamation boundaries

Let N be the number of message occurrences, B their total canonical bytes, and
D the new suffix. A confirmed immutable append prepares O(D) new message bodies
and sequence nodes, plus the logarithmic sequence frontier. Frozen message
concatenation reuses the predecessor SHA state and hashes only the appended
bytes; repeated digest requests do not rehash the history. A frozen retry-state
envelope changes only the terminal message and shares the immutable prefix.
These are content operations, not claims about total SQL, model input, or turn
latency.

Runtime's accepted transcript has an explicit immutable-prefix/append contract.
Its recorder freezes only the new message and carries that snapshot through
pending observations and owned checkpoint staging. This avoids rescanning the
accepted transcript at each append. It is separate from the mutable SDK model
context: a transcript append is not evidence that a hook left that context
unchanged. Public/custom storage boundaries still receive their declared lists.

The SDK exposes mutable history and nested message content to application hooks.
Capturing that arbitrary history still requires O(B) work per boundary to notice
earlier edits. Runtime freezes the logical checkpoint before asynchronous
publication, then converts it to the native representation once and shares the
frozen result through SQL preparation and confirmation. The two representations
can differ for host input descriptors and retry metadata. Object identity or
message count alone is never proof that old content is unchanged. N successive
growing mutable histories can therefore still require quadratic cumulative
capture work; preventing that would require a different SDK mutation contract.

Cold recovery must read and validate the retained history, O(B) in the result
size. It decodes each selected snapshot once and reuses that decoded value for
the returned result and its content proof. Listing every historical snapshot is
proportional to the total requested result, which may itself be quadratic for
successively longer snapshots. Rewrites and cold writers may reconstruct
sequence metadata; they must not assume an in-process committed prefix proof.

Logical retained storage is proportional to unique message bodies, occurrence
nodes and replay headers. Repeated copies of a shared body are not charged as
new content, but each distinct snapshot replay key remains a retained identity.
Keeping all keys and all user-visible history cannot provide constant space.
Configured snapshot pruning retires roots while preserving replay tombstones
and the latest complete recovery point. It does not authorize dropping history
owned by Conversation, Trace, a task handoff, or another retained snapshot.
Active snapshots use the `(store_locator, run_id, pruned)` index and equality
on the non-null boolean, including on MySQL 5.7. Tombstones therefore do not
expand the active scan. Pruning reads one row containing the retention cutoff
and latest complete ID, then retires older roots in metadata batches of at most
128, without loading an unbounded client-side list. With a fixed retention limit K, active metadata work is O(K),
independent of historical tombstones. Reducing an unlimited existing history
can still require a larger one-time scan and update. The update also preserves
complete points that become visible after the retention read.

Native SQL message and sequence reclamation is explicit offline maintenance.
Call `SqlStepStore.purge_unreferenced_content(exclusive=guard)` only after closing
all other adapters to the database, including adapters in other processes. The
guard must drain and exclude remaining readers and writers for the complete
maintenance operation. Closing only new admission is insufficient: no prepared
publication or confirmed-content cache may survive that window. The collector
invalidates its own context's content caches before normal work resumes; it
cannot invalidate another process's memory. Reopen other adapters after cleanup.

The collector follows committed State and snapshot roots directly. There is no
derived edge table, per-commit cleanup transaction, or background collector.
Replay tombstones and all visible retained histories remain owned. Terminal
state alone never authorizes deleting them. Partial-slice roots retain the
sequence dependencies required to read their visible messages.

Owner selection and native SQL row capture share one consistent read snapshot.
Decoding and external object reads occur after releasing that transaction; a
paused iterator does not retain a database transaction. A bare native root is a
locator rather than a permanent retention claim. Normal publication reuses this
adapter's committed content and its successful immutable INSERTs in the same
transaction; it does not query physical row IDs merely to confirm that content.
The offline lifecycle above is therefore required before reclaiming dependencies.
A reopened writer can reconstruct reclaimed content from original messages under
a new owner, but retrying a pruned replay key must not resurrect its old snapshot.

Offline collection discovers orphan candidates by identity, validates retained
bodies in batches of at most 128 before deleting anything, and never loads orphan
bodies merely to delete them. Its retained root and sequence metadata still
scale with the namespace. A single large retained body may exceed the typical
batch size: this is bounded by body count, not a fixed byte cap. Existing offline
exclusion and unresolved-retention checks remain.

## Why other storage owners remain

StateStore is the shared CAS/transaction layer for records, aliases, sequences,
facts and operations, not another execution history. Execution owns admission,
principal, producer fences, cancellation, budgets and terminal handoff. Task
owns graph dependencies, scheduling leases and node outcomes across attempts.
Conversation owns cross-run continuation, branches and committed turn order.
None can be recovered reliably from native message snapshots alone.

Trace retains provider requests, partial/failed responses, usage and timing that
are not transcript messages. Shared run/event/message content references its
native owner where available; trace-only and independent storage routes remain
supported. The memory route uses the same state-backed interaction archive as
SQL, rather than maintaining a second private interaction implementation.
Checkpoint control owns tool-effect admission, fencing and unknown outcomes;
native snapshots remain the recovery history owner. History is an authorized
read facade, not an additional durable database.

AssetStore owns logical asset versions, ObjectStore owns immutable file and attachment bytes,
Memory owns cross-execution mutable state, and Evaluation and Metrics own their
independent evidence and observations. Those semantics are not removable copies
of StepStore. Large execution bindings, complete stored inputs (including their
model-visible views), results and prepared terminal outcomes use the existing
content archive in the database. Only declared Execution slots contain references;
ordinary JSON is opaque. Small values stay with their Execution row. Terminal
publication still folds a matching recovery outcome into the canonical result.
Their physical placement does not create a second mutable source of truth.

Control writes reuse immutable value encodings and existing content addresses.
A confirmed Execution observation permits retaining its references without a
source readback or another body publication. Weak encoding entries expire with
the immutable values; they never prove that a body exists. Complete reads still
check the referenced scope and original body bytes, and batch reads decode each
shared input or result body once. New bodies are prepared before entering the owning transaction
and published atomically with the Execution record. Failure, cancellation and
unknown commit handling keep the same source receipts and retry rules.

Execution inspection and child listings decode only their management projection
and binding, preserving tenant and actor authorization and management-field checks. Task wait polls this
projection, then reads the complete terminal or recovery result when required.
Metadata reads do not substitute for full-content integrity validation. Native
history capture enlists the Execution archive in its read snapshot. A cold reader
that first discovers a declared content reference opens the existing archive
outside the callback and restarts that read-only capture once. It discards the
first capture's observations and rechecks session ownership; inline-only reads
perform no archive discovery. Missing content and unrelated scope failures still
fail closed. Portable snapshots and offline collection follow the references and the typed
binary attachments in the resolved content, with unchanged retention policy.

Conversation turn receipts retain execution identity and message range, not a
second input, result, error or timestamp payload. Execution is the sole terminal
content owner. Its first completion time remains stable while later handoff and
retention-control updates may advance the record's normal update time. The
repository's existing conditional writes preserve terminal facts; no additional
terminal signature or content digest is introduced. Timeline pages batch-read
the required Execution fields without expanding frozen bindings. Durable
Conversation already requires durable Execution. Missing or mismatched owners
fail closed instead of serving an independent stale copy.

See [storage layout](storage-layout.md) for the direct binary body format, typed
attachments, capture cleanup and the complete SQL table decisions.

## Verification

Focused tests cover native continuation and record contents, model-node response
publication, registration replay, Runtime binding, failure rescue, nested lineage,
commit-before-notification, SQL rollback/lost ACK, shared-transaction publication,
no source reads on the known-new boundary, cross-context/scope rejection, pruning,
body collection and replay tombstones. Real MySQL server execution and whole-turn
cost are separate evidence requirements, not inferred from SQLite or SQL compilation.
