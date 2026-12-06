# Native Subagent execution progress

**Priority:** P0. **Status:** design draft, not a public API freeze.

## Problem and boundaries

A parent awaiting a delegation, a live UI and a recovery operator need to answer different questions: which child was actually admitted, what it is doing, and what it delivered. A final receipt cannot answer the first two while the child runs. The current receipt also conflates the parent model's next decision with an SDK delivery abstraction. Existing delegation already binds a persisted child to its root, immediate parent and invocation. The wait/recovery paths project its final receipt; observation already has a cursor and authorization. Use those facts directly rather than inferring progress from trace formatting, model text or tool output.

- **Execution lifecycle** is owned by the SDK. It describes the actual child, using the existing execution state (no second state machine, inferred success or fictitious phases). A child becomes visible after the binding commits; a terminal lifecycle is shown only from settled execution truth. Pre-admission rejection is a parent invocation error, not a failed child. Child terminal and parent receipt settlement can be observed separately.
- **Activity** is derived from existing structured execution events, where available (e.g. model request, tool operation and nested delegation). Concurrent activities can overlap; do not manufacture a single current step or completion percentage. Drop neither authoritative links nor terminal facts to make a display quieter.
- **Business milestones** are optional facts reported by a host or trusted integration bound to the active child. The SDK handles the generic envelope and ordering, not business labels, transitions, percentages or completion. Terminal results have their own model-facing contract below. Progress cannot validate output, establish a partial result, or override cancellation.
- No SDK import of a host domain package, hardcoded workflow, business mapping, or host storage dependency. No new model-facing delegation argument, no synthetic model call, and no default copying of tool arguments, prompts, logs or large business objects into the progress stream.

## Delegation contract: assignment, observation and result

A parent needs to know what was assigned, what is happening, what it can use now, and what may need action. Keep these concerns separate. The API spellings in this section are pseudocode; the ownership and behavior are the contract.

### 1. Assignment: ask the model only for a task, target and files

```python
delegate_task(task="Check the supplied records and report verified findings",
              id="reviewer", files=["inputs/records.json"])
```

`task` is required. A known Subagent ID can be passed directly; discovery is needed only when unknown. Omit `id` to inherit the current agent configuration. `files` are optional workspace-relative file paths, not evidence references. The SDK binds the authorized child, parent invocation and stable execution identity; the host owns the registered schemas. The model never passes credentials, state, progress or cursors.

### 2. Observation: execution facts plus optional host milestones

```python
snapshot = await execution.progress_snapshot()  # authorized tree + opaque resume cursor
render(snapshot.nodes)
async for update in execution.watch(cursor=snapshot.cursor, include_progress=True):
    upsert_by_execution_id(update)

# Optional trusted host path, bound to the current child. Not a model tool.
await child_context.report_progress("records.checked", {"done": 2, "total": 3})
```

Use the existing execution observation transport and cursor. A newly admitted child is a topology update even at event position zero; its first real event remains deliverable. Existing watch and wait consumers keep their original event type. The SDK owns lifecycle, lineage, ordering and cursor authorization. Hosts may instead join their own status by execution ID and publish nothing to the SDK. An optional milestone is namespaced, bounded and never sets execution or result status. Milestone replay is offered only if backed by the existing durable observation owner; no second progress store. Reporting and slow UI subscribers must not block completion, cancellation, or the parent receipt. Progress is not injected into the parent model context by default.

### 3. Terminal receipt: execution, formal output, and host data

```python
# Host registration; at most one optional projection for a resolved child binding.
bind_result_data(
    agent="reviewer",
    schema=ReviewData,                 # host-owned, describes every model-visible field
    project=read_verified_review_data, # read-only, keyed to committed child facts
)

# Example receipt, orthogonal execution and business outcomes.
{
    "execution_id": "child-1",
    "execution_status": "succeeded",
    "output": {"report_ref": "RPT-123"},
    "data": {"status": "needs_review", "evidence_refs": ["EV-123"]}
}

# Failed/cancelled execution can still provide confirmed, usable host data.
{
    "execution_id": "child-2",
    "execution_status": "failed",
    "error": {"code": "<runtime error code>", "message": "<safe reason>"},
    "data": {"saved_refs": ["EV-456"], "next_action": "Check the unresolved source"}
}
```

- `execution_id`, `execution_status` and safe `error` belong to the SDK. Failure and cancellation stay on the existing tool error channel. A rejected invocation without an admitted child does not invent an execution identity.
- `output` is only the successful child output validated by `output_schema`. `data` is a separate optional, schema-described business object on any terminal disposition. The host owns its shape, states and semantics; the SDK does not require a status field, interpret values or use them to trigger retries. Validate against the resolved host schema and payload budget, not a global business enum. A host with no extension pays no projection cost and gets no `data` field. Never duplicate `output`, dump progress logs or attach secrets/raw payloads.
- Surface the resolved child schema/field descriptions through registration-facing documentation and the normal Subagent discovery path; the core tool arguments stay unchanged. Known IDs remain directly callable. For inherited configuration use that binding's schema, not whichever definition happens to be current when a run recovers.
- Reuse the existing terminal read-only projection and canonical result receipt; freeze the extension binding at admission. The projection consumes committed facts scoped to the child/invocation and a stable terminal snapshot/version, never today's mutable business status. Persist the projected result as part of the existing parent tool receipt. Replay an established receipt as-is; if receipt settlement was interrupted, recover from the same child and same committed facts without rerunning effects. If the optional projection is invalid or cannot be established, keep the true lifecycle/output/error, expose the unavailable extension through a bounded diagnostic (do not pretend empty data or resend the child), and do not expose unsafe details.
- Remove `delivery`, `delivery_status`, and `partial_result` from the proposed new Subagent receipt. Update producer, actual model receipt, prompts/examples, trace/history and consumers together; only historical readers interpret old records when needed. Do not rewrite stored history. Unrelated batch-tool receipt contracts are out of scope.

### Acceptance

- Two unrelated host adapters: a review with custom `needs_review` state and a batch producer with verified artifact references, no business status field. The same SDK path handles both without SDK changes; a plain unextended call works unchanged in behavior.
- At the actual delegate tool entry point: verify success with schema-validated output, failed/cancelled with and without data, budget exhaustion, invalid or unavailable extension data, and uncertain side effects. Verify same recovered receipt and no duplicate actions. Trace consumes bounded SDK facts, not arbitrary host data.
- Verify snapshot-to-watch, zero-event child, nested children, cursor authorization and replay, slow or detached subscribers, and capability isolation. Measure the no-extension path and validate that optional reporting cannot delay settlement.

## Proposed consumers and extension

1. **Read now.** A host reads the authorized child tree and current execution states by root or parent, or a single child by execution ID. Return stable root/parent/child/invocation links and sibling ordering. Child relationships come from persisted admission, not an in-process notification. Scope descendants using the existing authorization model; progress grants no new access.
2. **Follow and reconnect.** Extend the existing authorized execution observation path, with an optional descendant scope; provide a snapshot with an opaque resume position from the same per-execution views. Live UI/SSE and offline Trace replay share facts; they are adapters, not new SDK transports. Use stable event identity for dedupe, preserve per-child order and use the established explicit reset/reload behavior for unusable cursors. Do not invent cross-child ordering from timestamps. Slow or disconnected viewers never hold up child execution or settlement.
3. **Connect a host milestone.** Expose one execution-bound reporting surface to host code, not a model tool or a public raw event write. A host may publish a small namespaced milestone with a stable key and optional bounded, safe metadata. The SDK attaches identity and ordering, validates envelope/size and rejects stale or post-terminal writes; it never interprets custom values or accepts a caller-supplied identity override. The host can map events to UI copy or combine its own authoritative state on read. If a milestone must survive disconnect or restart, use the existing durable observation path with replay-safe identity; do not add a new ledger or duplicate domain rows. If that path cannot uphold the required guarantees, document the gap before adding any persistence. Optional progress reporting must not mask an original error, block cancellation, or delay a terminal receipt.

Examples: an IDE consumes content-free descendant watch for the execution tree and tool/model activity. A batch dashboard joins item counts from its own store to the SDK lifecycle by child execution ID. Neither example needs SDK writes or business logic. Only hosts that need their own milestones in the same SDK stream/replay need opt-in reporting; the existing settled result projection is not a live progress hook. Nested and parallel children use the same lifecycle contract. No public method names or wire fields are finalized in this draft.

## Reuse confirmed in the current SDK

- `SubagentDispatcher.dispatch` and native admission already persist root/parent/invocation lineage before the launch proceeds. Recovery reuses that same child. Reuse the execution tree's durable discovery, not a separate parent-child table. The local broker hint arrives after dispatch returns and is not guaranteed after an interrupted admission; it is a wake-up optimization, never the source of truth.
- `Execution.watch(include_descendants=True)` already exposes descendant events and reconciling with durable records. Use this for UI subscribers; `wait(on_event=...)` has different observer-failure semantics. Keep root/tenant/content cursor binding and authorization on each newly discovered or replayed execution; verify the existing child metadata read and event read do not expose different access scopes.
- `ExecutionTreeStreamer.capture()` already has authorized execution views and per-execution event cutoffs. The first implementation slice should expose a lifecycle-only read plus handoff to the existing watch cursor. This is a per-execution vector, not a globally atomic snapshot. A child discovered after capture starts at its existing initial event position. Bootstrapping activities already in flight requires replay/projection; a lifecycle cursor alone must not silently claim to include them.
- Plain tree watch follows newly discovered children but emits an outward frame only for a child source event. The existing model-interaction projection can discover a child earlier, but it is not a lifecycle/topology contract. Keep plain watch and wait compatible; expose any topology frames only through an opt-in progress projection. A newly visible child has position zero and its first real event remains observable. Check child read authorization before exposing its identity, including when the parent is readable but the child is not. Do not invent a source sequence number or a fake model/tool event.

## Implementation and acceptance

- First prove the current admission → event → wait/receipt → recovery path. Cover both normal and native delegation and reconcile durable links after restart; review compatibility with existing observers.
- Then implement snapshot/follow/replay against existing execution observation, with lightweight summaries by default. Cover nested siblings, reconnect between snapshot and follow, duplicated/out-of-order delivery, cancellation, failed/timed-out admission, terminal child before parent receipt settles, reopen, and access denied. Include host-free tests.
- Add the smallest generic host-reporting surface only after the native path is clear. Prove two unrelated host adapters work without SDK modifications, including rejected oversized/stale writes and producer authority. Check that consumer disconnect, slow observers and optional reporting failure do not delay settlement. Verify default no-opt-in work adds no per-tool DB writes, and record read fan-out with many children.
- Verify an actual downstream can read, subscribe and attach custom milestones using public SDK APIs only. Keep any downstream implementation in its own repository. Verify the redesigned model receipt preserves final output validation, safe errors and confirmed host data through idempotent recovery.
