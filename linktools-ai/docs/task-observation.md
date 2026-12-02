# Watching and waiting for Runtime operations

`Execution`, `TaskGraphRun`, and `EvaluationRun` expose `watch()` and `wait()`.
Watch is an async iterator. Wait optionally delivers events to `on_event` while
waiting for authoritative state, and always returns `WaitResult`:

```python
from linktools.ai.execution import TaskGraphRunEvent

async def publish(event: TaskGraphRunEvent) -> None:
    await projection.apply_idempotently(event)

outcome = await run.wait(
    on_event=publish,
    cursor=saved_cursor,
    include_event_content=False,
    timeout_seconds=120.0,
    close_timeout_seconds=5.0,
)
await projection.record_wait_result(outcome.result, status=outcome.result.wait_status)
await projection.save_cursor(outcome.cursor)
if outcome.observation_error is not None:
    await projection.show_observation_gap()

# No callback: the result container is unchanged, and no stream is started.
outcome = await execution.wait()
output = outcome.result.output

# Observation only: save each cursor after successful consumption.
async for item in run.watch(cursor=saved_cursor, include_content=False):
    await publish(item)
    saved_cursor = item.cursor
```

The projection methods above belong to the application. TaskEngine
and its UI/storage implementation are outside this repository.

## Results and stopping states

Use `await engine.inspect(graph_id, principal=principal)` for an authorized,
read-only graph status check. It returns `TaskGraphInspection` with graph and
node status, safe node diagnostics, execution IDs, and the event sequence; authorized absence
returns `None`. This path does not activate the graph or fetch task definitions,
inputs, or output bodies. Use `run.state()` for definition metadata.
Snapshot restore derives the graph summary if the archive omits it; inspection
does not lazily reconstruct it from definitions.

`WaitResult[T]` contains only `result`, `cursor`, and `observation_error`.
The result never changes shape based on whether `on_event` is supplied:

- Execution and RuntimeExecutions.wait return `WaitResult[ExecutionResult]`
- Agent.run/plan and Session.run/plan forward the same observation options and
  return `WaitResult[ExecutionResult]`, preserving diagnostics and cursors
- TaskGraphRun.wait returns `WaitResult[TaskGraphInfo]` by default, or
  `WaitResult[TaskGraphState]` with `include_content=True`. Both come from the
  same stopping service read. No second state read reconstructs the result
- EvaluationRun.wait returns `WaitResult[EvaluationView]`

Execution stops at SUCCEEDED, FAILED, or CANCELLED, and preserves local terminal
worker cleanup/failure checking. WAITING_DEFERRED continues waiting;
RECOVERY_REQUIRED raises its recovery error. Failed and cancelled results may
return normally without output.

Graph terminal states, RECOVERY_REQUIRED, and stable WAITING stop the wait.
`result.status` is the durable raw status. `result.wait_status` also projects raw
RUNNING to WAITING when unfinished nodes cannot run and at least one is waiting.
This is a computed property, not persisted state. `result.node_states` replaces
old wait payloads' `node_results`; node output content remains in
`results()`, `result()`, and `result_ref()`.

The returned graph includes all current nodes, including dynamically expanded
ones. `await run.state()` reads safe current metadata; use
`await run.state(include_content=True)` for raw node definitions and invocation
inputs together with their current state. This replaces the redundant SDK
`inspect()` read. It is a fresh snapshot, not the original submitted definition
or necessarily the same stopping snapshot returned by wait.

Evaluation stops at complete, cancelled, or needs_attention. A return is not
necessarily business success. Ordinary human scoring may remain running while a
graph is WAITING, until a score is supplied or the wait times out.

Without a callback, cursor must be None. With a callback, cursor and
include_event_content identify the same observation scope as watch's
include_content. Graph wait's separate include_content controls only the result;
it does not change cursor compatibility or callback payloads. New Agent/Session
run/plan calls do not accept a cursor: resume observation on the existing handle.

## Delivery, preparation, and cleanup

Callbacks run serially. A successful callback return acknowledges its item
cursor. Failure, cancellation, or unfinished delivery keeps the previous ACK;
if no item succeeds, the input cursor is preserved. Durable sequence watermarks
advance only for durable events. `ExecutionEvent.event_seq` and
`TaskEvent.event_seq` are one-based within their execution or graph. Execution
stream events expose this coordinate as `durable_seq`; live deltas have
`durable_seq=None` and do not advance durable watermarks. Low-level event
readers resume with `after_event_seq`; execution-tree readers use the
per-execution `after_event_seqs` mapping.
External side effects require an idempotent consumer; delivery is at least once.

Live preview positions are separate from durable event sequences. When the
bounded preview range is still available, reconnect resumes after the text
already acknowledged, including inside a coalesced delta. Keep displayed text
and thinking across that reconnect. A `STREAM_RESET` event invalidates only the
preview for its execution; clear that preview before applying subsequent deltas.
Transport changes, producer epochs, or discarded ranges can require this reset.
Cursors are resume state, not event identifiers: do not suppress a received frame
because its opaque cursor equals an earlier frame's cursor.

Cursors are opaque and bind namespace, tenant, operation identity, observation
kind, and content mode. Graph, execution, and evaluation cursors are not
interchangeable. Owner and known resumed-member validation completes before an
already-finished authoritative waiter may short-circuit observation. Dynamic
members are validated when discovered.

Execution and graph waits with a callback perform a bounded final drain after
the authoritative waiter returns. Execution wait first drains its live stream,
then replays a finite durable execution-tree boundary. Graph wait switches to a
finite graph/execution replay and current graph/model metadata compensation;
it does not promise delivery of every transient token or request transition.
Stream EOF alone does not finish the authoritative wait. Evaluation wait keeps
its own stopping behavior and can stop before its standalone watch finishes.

Final drain has an internal five-second maximum, shortened to the remaining
`timeout_seconds` budget. This maximum also applies when timeout is None. It
does not borrow `close_timeout_seconds`, which remains a separate cleanup
budget. If the authoritative result has already arrived but drain time or
provable coverage is insufficient, the result is preserved with a stream
`observation_error` whose `safe_details["phase"]` is `"drain"`. The returned
cursor is still the last successful callback ACK. Reconnect from it to replay
remaining durable facts and obtain a new current projection.

Timeout must be a finite nonnegative number or None; close_timeout_seconds must
be finite and positive. Booleans, NaN, infinity, non-callable on_event, invalid
content mode, and cursor without a callback are rejected before tasks start.
Agent/Session convenience methods validate these options before admission.

SDK deadlines include observation preparation. Before an authoritative result
is available, expiry raises `AIError(WAIT_TIMEOUT)` with scope, resource_id,
and last ACK cursor. A result available in the same completion round is retained;
an unfinished drain becomes an observation diagnostic instead. The deadline begins at the bound
handle wait; Agent/Session start and facade get are outside it. Raw services keep
their own timeout contracts and do not receive user callbacks.

Optional presentation transport failures and incomplete bounded final drain
degrade to `observation_error`. Authorization, cursor, lineage, durable read, codec and
integrity failures propagate. A callback's ordinary exception, including AIError
or TimeoutError, becomes `ObservationError(origin="callback")` with its cause
and previous ACK. Cancellation is not translated.

For long-running work, `wait(on_event=..., raise_on_stream_error=True)` opts into
early notification when the observation source fails. After closing this one
observer, the wait raises the existing `ObservationError(origin="stream")` with
the last successfully acknowledged `cursor`; it does not cancel the execution,
graph, or evaluation. The host may resume the same handle with
`wait(on_event=..., cursor=error.cursor, raise_on_stream_error=True)`. Keep these
calls serial: do not start a separate `watch()` alongside the wait, and do not
restart the business work merely because observation failed. Retry decisions
and backoff belong to the caller; the SDK does not reconnect automatically.

The flag defaults to False, preserving the ordinary authoritative wait. Without
`on_event` there is no observation source, so the flag has no effect. An already
available authoritative result remains a `WaitResult` with its observation
diagnostic; authoritative failures and caller cancellation still propagate.
The flag does not reclassify callback, model, business, authorization, cursor,
or durable-data errors. A cleanup failure takes precedence over this optional
source fault: `phase="cleanup", cleanup_pending=True` means the observer has
not stopped, so the host must finish owner cleanup before reconnecting. A
stream-error exception is not a terminal business result.

Simultaneous failure priority is cancellation, authoritative waiter failure,
watch contract failure, callback failure, SDK deadline, then cleanup failure.
Local cleanup has its own close budget. Runtime retains unfinished tasks and
rejects new waits while closing; Runtime.close cancels all sessions before
waiting for any one to drain, and can be retried if noncooperative tasks remain.
A cleanup timeout is not successful completion. It reports phase="cleanup" and
cleanup_pending=True unless a higher-priority error already wins.

Timeout plus cleanup may take both budgets. Blocking synchronous code and
cancellation-resistant coroutines cannot be forcibly stopped by Python; the
bounds require a schedulable event loop. No automatic thread/process is created.
Waiting, watching, timeout and caller cancellation do not cancel durable work.

## Graph and model metadata on one stream

`TaskGraphRunEvent.event` is a typed union of `TaskEvent`, `ExecutionTreeEvent`,
`TaskGraphProjection`, and `TaskModelProjection`. Use the same graph `watch()`
or `wait(on_event=...)` to consume all four; no second model-history observer is
needed.

- `TaskGraphProjection.graph` is a complete, content-safe `TaskGraphInfo`,
  including node definitions, dependencies, node states, and execution bindings.
  Initial connection and reconnect provide a current view; definition and
  binding changes refresh it before dependent execution updates. Nodes without
  Agent executions remain visible without invented execution identities
- `TaskModelProjection.item` is a metadata-only `ModelInteractionItem`, with
  execution/run/request identity, status, timestamps, duration, per-request
  usage and error code. The projection preserves root, parent and invocation
  lineage. `visibility` distinguishes `local_staging` from `durable_history`.
  Request and response bodies remain omitted even when event content is enabled
- `TaskGraphProjection.phase` is `initial`, `update`, or `final`. Only a
  projection with a non-None `coverage` is a coverage checkpoint. A final-phase
  graph view alone does not certify that replay or model compensation finished

Graph projection ordering uses `graph.event_seq`, the position of the state
read. It may be newer than raw Task events subsequently replayed from the input
cursor. Keep the newer view while processing older events; never overwrite it
with an older wait result or replayed state. A higher graph sequence may
legitimately return to RUNNING after recovery.

Model upserts use `(execution_id, agent_run_seq, model_request_seq)`. Terminal
metadata dominates RUNNING for the same request, duplicate terminal delivery
is idempotent, and conflicting terminal facts are integrity errors. Assign
request usage when updating that identity; do not add it again on replay or
confuse it with a parent's aggregate usage. RUNNING usage is unknown (`None`),
not zero. A request can finish without advancing its request-sequence high water;
the observer reconciles active identities as well as newly added requests.

Synthetic views and checkpoints retain the current durable cursor position.
Their graph and model cutoffs are source-read boundaries, not ACKs and not an
atomic snapshot spanning owners. Initial compensation is repeated even with a
saved cursor. The callback must commit its own idempotent state update before
returning; only that successful return acknowledges the delivery.

Coverage declares per-node execution event positions, visible model request
cutoffs (`model_cutoffs`) and archived prefixes (`durable_model_cutoffs`),
executions with locally available activity, unavailable active-request sources,
unavailable history, and separate
`durable_events_complete` and `state_complete` flags. An initial checkpoint can
cover current metadata before durable replay has caught up. A successfully
ACKed final checkpoint covers only its declared finite membership and cutoffs;
later admissions belong to a subsequent observation. At WAITING or
RECOVERY_REQUIRED, RUNNING requests can legitimately remain in that boundary.

`unavailable_active_execution_ids` names nonterminal executions whose local
request staging is unavailable; `unavailable_execution_ids` names unavailable
retained history. Either restriction makes `state_complete` false. A final
checkpoint with that restriction is followed by a drain observation diagnostic
with reason `model_state_coverage_unavailable`; it does not discard the
authoritative result.

Active request compensation is available in the producing Runtime. Another
Runtime or a reopened History reader sees committed retained history and cannot
prove the absence of uncommitted active requests. Check coverage availability
instead of interpreting an empty model list as no activity. Unflushed starts and
transient deltas are not recoverable after a producer crash. No durable-start
journal, globally ordered event bus, or exactly-once delivery is implied.

Initial model reads scale with visible history. Subsequent reconciliation uses
known executions, request suffixes and active identities, with coalesced local
notifications and periodic durable checks. Definition/binding refreshes still
read a complete graph view; there is no per-token full-graph/history scan or
public graph-patch protocol. Store high-water reads can still inspect staged
identities, so incremental delivery is not a constant-cost guarantee for the
underlying storage reads.

## Recursive execution trees and evaluation graphs

Execution.watch observes the selected execution and arbitrarily deep descendants.
A SUBAGENT may itself be selected as the observation root. Depth is relative to
that selected root; real parent/root/lineage metadata is preserved. Graph.watch
uses the same tree observation for its agent node bindings, including dynamic
and recovered nodes. Order is guaranteed per execution, not globally across
independent streams. N discovered executions require O(N) streams and cursor
entries; cross-process discovery polls durable child records.

After all current streams reach EOF, one final discovery pass drains members
found then. Membership established after that pass belongs to a later watch.
EOF is an observation-phase boundary, not proof that admission permanently
closed the execution subtree. Live deltas are not persisted and cannot be
recovered across a disconnect; durable facts and existing content APIs remain
available.

Evaluation.watch yields existing TaskGraphRunEvent objects from confirmed
intents, including released graphs for history. Unconfirmed intents remain
invisible until confirmation; watching never admits, ticks, or reconciles them.
Target-to-scorer gaps do not end evaluation observation. A known graph that
resumes after a WAITING EOF is reopened from its delivered cursor when its
durable graph watermark advances.

An evaluation cursor wraps a graph-id-to-graph-cursor map. Even child cleanup
errors report the evaluation cursor. Complete/cancelled/needs_attention capture
final confirmed members and finite per-stream durable cutoffs, then drain from
the delivered watermarks without waiting for RUNNING/WAITING child streams to
end. These vector cutoffs are not a cross-stream atomic snapshot. A later
reconcile can be observed with another watch; rescore has a separate identity.
Evaluation wait may stop before this standalone-watch drain finishes.

TaskGraphRun.replay remains a finite historical replay plus result read, not an
alias for watch. Content/history pagination remains a separate capability:
ordinary history/trace/transcript preserve their existing scope; recursive tree
watch does not silently change their ordering or paging contracts.
For immediate same-Runtime content readback and event locators, see
[Runtime history](runtime-history.md).

Unified observation does not add shared actual-consumption budgets, selective
graph reruns, cross-graph resource pools, or declarative result selection.
Shared actual usage budgets are described in [run budgets](run-budgets.md).
The other capabilities remain future work. Existing `TaskGraphLimits.max_budget`
is a static node-cost limit, not a shared model-token or provider-billing budget.

## Cancellation and results paging

Use a stable idempotency key for one explicit cancellation intent:

```python
await run.cancel(idempotency_key=saved_cancel_key, force=False)
```

Control may commit after its caller times out or is cancelled. Read state back:
CANCELLED confirms cancellation; another terminal state confirms that outcome;
nonterminal state requires reconciliation with the same key; a failed readback
means outcome unknown. Never infer non-commit or silently enable force.

Graph results pages bind a graph sequence. A within-page change raises
STORAGE_CONFLICT; a between-page sequence change raises CURSOR_INVALID. Discard
unpublished partial pages and restart, with a bounded application retry budget.
Publish only after next_cursor is None. Respect content_included and byte limits;
a result page and the earlier wait result are not a cross-store transaction.

For example, collect a complete page set before publishing any of it:

```python
from linktools.ai.errors import AIError, ErrorCode

for attempt in range(3):
    items = []
    cursor = None
    try:
        while True:
            page = await run.results(cursor=cursor, include_content=True)
            items.extend(page.items)
            cursor = page.next_cursor
            if cursor is None:
                break
    except AIError as error:
        if error.code not in {ErrorCode.CURSOR_INVALID, ErrorCode.STORAGE_CONFLICT}:
            raise
        if attempt == 2:
            raise  # Leave the previous published view intact.
    else:
        await publish_results(items)  # Application-owned publication.
        break
```

This retry applies to graph results, not every `Page`: history cursors continue
a fixed high-water range; model-interaction cursors fix request identities but
allow their lifecycle state to advance. See [Runtime history](runtime-history.md).

## Unreleased source and wire migration

This is a breaking pre-release change with no compatibility aliases:

- Replace observe callbacks with async iteration over watch, and wait_observed
  with wait(on_event=...). Replace TaskGraphWaitResult with WaitResult
- Wait/run/plan observation content uses include_event_content; graph wait's
  include_content selects only its result projection. Watch keeps include_content
- Trace no longer accepts include_content; read bodies using history or
  model_interactions with the returned execution/run locators
- TaskGraphRun.inspect is consolidated into state(include_content=True), which
  also returns node states and the graph event sequence
- Old result.output/status access on SDK wait/run/plan becomes
  outcome.result.output/status. Graph display status is result.wait_status
- RuntimeHistory.task_events/list_events become
  list_task_events/list_execution_events
- CapabilityLoadContext.read_current resolves one set of Asset version references.
  There is no global source-freeze or verify_source_revision step; each read
  verifies its selected bytes, and later resolutions can observe source changes
- AssetStore and StorageOverlay no longer expose layer-ambiguous numeric history.
  Capture layer-qualified references with AssetStore.resolve_versions(keys) and
  read them with read_versions(refs); numeric history remains backend-local
- Local Skill resources use DirectoryAssetBackend and RuntimeFeatures.resolve().
  Runtime consumes the live declaration or its borrowed source; each resolution
  supplies AssetSkillSource with its versioned reader and SkillSourceRef
- EvaluationRun.report becomes create_report; RuntimeEvaluations.compare becomes
  create_comparison_report. These methods create and persist reports
- Skill/Subagent instructions aliases are removed; use get_instructions.
  EventRepository.append is removed; use append_expected
- ObservationError, OBSERVER_FAILED and OBSERVATION_FAILED replace the old
  task-prefixed observation names. Public watch uses opaque cursors only
- StepEvent.kind/EventKind become event_type/StepEventType with uppercase values:
  AGENT_RUN_STARTED/SUCCEEDED/INTERRUPTED/FAILED,
  MODEL_REQUEST_STARTED/SUCCEEDED/FAILED/CANCELLED, and
  TOOL_CALL_STARTED/SUCCEEDED/FAILED
- LiveDelta/DurableBoundary and ExecutionDelta use event_type. Tool payloads use
  error_code. MODEL_REQUEST_FINISHED and TOOL_CALL_FINISHED keep their distinct
  status-bearing boundary meaning, including failure/cancellation
- Cancellation history uses the explicit current cancellation fact, with no
  legacy failed-plus-cancel-code reinterpretation

StepEvent fields, marker values, archive entries and idempotency projections
change durable wire bytes. Existing development databases, archives, snapshots
and files using the former wire may no longer load. Current writers/readers and
owned test fixtures are updated together without a format/schema version bump.
No startup conversion, dual read, data deletion or real-data migration is run.
Preserve existing data; an offline conversion or deliberate rebuild requires an
explicit separately authorized operation before using it with the new code.

Earlier source cleanup in this branch also removed get_at_version and atomic
writer aliases, renamed EvaluationRecord.experiment_id and
OperationLedgerRepositoryImpl, and centralized model_binding_error. Storage
key ownership changes themselves retain their prior key bytes.

## Opt-in execution model metadata

`Execution.watch()` and `Execution.wait()` accept
`include_model_interactions=True`; `runtime.executions.wait()` forwards the
same option. The default remains tree events only. In the opt-in mode each
`ExecutionObservationEvent` wraps either an `ExecutionTreeEvent` or the existing
`TaskModelProjection`. Model items always omit request/response content, even
when tree content is requested. Agent and Session convenience calls do not
forward this option.

`Execution.watch(include_descendants=False)` observes only the selected execution,
including its optional model metadata and output previews. It does not discover
children, subscribe to child notifications, or add descendant model readers.
The default `include_descendants=True` keeps full-tree observation available for
explicit trace views. Both choices use the same authorized event and history
owners, content projections, cancellation cleanup, and finite final drain.

Root-only watch accepts a compatible root checkpoint. A cursor containing a
non-root durable position or preview position is rejected rather than silently
skipping that descendant. A root-only checkpoint can seed full-tree observation;
root events resume at their saved positions and newly included descendants start
at their own initial positions. Model metadata still requires its separate
metadata-mode cursor. This option changes observation scope, not execution or
cancellation scope, and does not change `wait()`'s tree callback behavior.

The outer cursor is the metadata-mode checkpoint. A wrapped tree event retains
its independent tree-only cursor; the two modes reject each other's cursors.
Metadata delivery reuses the current durable event coordinates. Every new
observation, including a reconnect or final wait, compensates current model
request snapshots again. Consumers upsert by execution ID, agent run sequence,
and model request sequence; they must not add duplicate usage or expect an
exactly-once model transition log.

Subscriptions precede model snapshots. The same owner reconciles active request
identities, durable suffixes, and the final finite authorized execution-tree and
model cutoffs. Incomplete final coverage remains a stream observation error in
`WaitResult`, preserving the authoritative result and last callback ACK.
Standalone watch raises that error instead of silently ending. Its drain uses
the same five-second maximum, and Runtime retains pending observer cleanup.
With no callback, `wait(include_model_interactions=True)` still starts no
observation and establishes no metadata coverage guarantee.

## Bounded graph cancellation settlement

`TaskGraphRun.cancel(settle_timeout_seconds=seconds)` opts into terminal
settlement. Omitting the argument or passing None retains submission plus a
current-state read, which may be nonterminal. The bounded form returns the
existing `TaskGraphResult` only after control completes and an authorized read
confirms SUCCEEDED, FAILED, CANCELLED, or BLOCKED. It preserves the actual
terminal state; WAITING and RECOVERY_REQUIRED are not terminal settlement.

One monotonic deadline covers activation, control, and all state reads. The
budget must be finite, nonnegative, and not boolean. Zero expires before
activation or control. Expiry raises `AIError(STORAGE_RECOVERY_REQUIRED)` with
`phase="cancel_settlement"`, graph ID, and reason `control_pending`,
`deadline_nonterminal`, `deadline_unknown`, or `cleanup_pending`. A known last
state is included as `graph_status`; unfinished owned work adds
`cleanup_pending=True`. This diagnostic never changes the durable graph status.
An accepted control operation remains Runtime-owned after timeout or caller
cancellation, including observation of its late failure. No extra read starts
after the deadline. Noncooperative drivers or cleanup do not become hard
real-time operations merely because the caller's wait is bounded.

Use the same explicit idempotency key and force setting when recovering an
uncertain cancellation intent. Settlement does not imply external effects were
undone, and `wait()` timeout still never requests cancellation. Applications
remain responsible for any later state snapshot, business notifications,
partial-result policy, or decision to cancel after a wait timeout.

The underlying `TaskGraphService.cancel()` accepts an optional synchronous
`admission_guard`. Bounded handles use it after graph authorization and directly
before the service creates its owned finalizer, with no intervening await.
Raising prevents admission. Passing this guard means accepting local control
ownership, not proving a durable operation was committed. The legacy handle
path does not pass the new keyword; custom services supporting bounded
settlement must implement the same handoff contract.
