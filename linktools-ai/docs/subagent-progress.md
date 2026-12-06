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
snapshot = await execution.capture_progress()  # authorized tree + opaque resume cursor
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
- `output` is only the successful child output validated by `output_schema`. `data` is a separate optional, schema-described business object on any terminal disposition. The host owns its shape, states and semantics; the SDK does not require a status field, interpret values or use them to trigger retries. Validate against the resolved host schema and payload budget, not a global business enum. A host with no extension pays no projection cost and gets no `data` field. Configured but unavailable is explicitly represented as `data: null`, not silently omitted. Never duplicate `output`, dump progress logs or attach secrets/raw payloads.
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

## Reuse for graph-owned Agent nodes

An Agent execution and the orchestration that started it are different things. A delegated child belongs to a parent tool invocation. A graph-owned Agent belongs to a graph node attempt. Neither owns the other's scheduling or result publication.

### Shared execution layer; two adapters

| Concern | Shared by Agent executions | Owned by the caller |
| --- | --- | --- |
| Live progress | Authorized execution tree, actual activity, optional host progress | Task graph shows node/attempt state; delegation shows invocation state |
| Terminal outcome | Actual execution identity/status and safe failure; optional typed host `data` | `delegate_task` tool receipt, or a graph consumer's dependency handoff |
| Formal output | Validate with the registered output schema | Graph publishes its existing successful node result; delegation returns its successful child `output` |
| Policy | No business interpretation of `data` | The graph/host decides which failed or cancelled dependencies a specific consumer can accept |

Move only the typed terminal-data projection out of the delegation-specific path and bind it to the resolved Agent execution configuration. Both callers can use it on demand. It is not a second execution result writer, a graph result status, or a replacement for a caller's policies. Do not run it automatically for every graph list/replay or write its payload to the graph result table. No extension means no hook call or extra I/O. Existing graph result listing and success-only result reads retain their contracts and budgets.

### Runtime flow (illustrative)

```python
# UI: use the graph to select an actual attempt, not to infer its model/tool details.
attempt = await graph.authorized_attempt(node_id, attempt_id)
if attempt.execution_id:
    render_progress(await execution_progress(attempt.execution_id))

# Graph business consumer: invoked only for a declared dependency.
attempt = await dependency.bound_terminal_attempt()
decision = dependency_policy(attempt.node_status, attempt.error_code)
if not decision.may_continue:
    return blocked_by(attempt)

output = await dependency.validated_output() if attempt.node_succeeded else ABSENT
data = (
    await resolve_agent_data(attempt.execution_id, attempt.committed_fact_ref)
    if decision.needs_host_data and attempt.execution_id else ABSENT
)
return dependency_handoff(status=attempt.node_status, output=output, data=data)
```

The graph binding supplies the authorized exact attempt and execution; consumers cannot substitute an execution ID or follow a mutable "latest attempt" pointer. A node blocked before Agent admission has no execution to query. A graph cancellation or node failure can differ from the Agent's terminal disposition; show the graph and execution states in their own contexts rather than rewriting either.

### Committed results, retries and recovery

- The host supplies only facts committed to the exact execution, via a stable committed reference or a fixed read scope that resolves the same version on retry. A child-written scratch file, an unconfirmed tool response or a mutable latest record is not evidence. If no stable reference exists, report unavailable rather than invent a version or duplicate large content in SDK storage. Do not require a distributed transaction across business stores.
- Verify both the graph/delegation binding and execution read authority before exposing identity or host data. Bind credentials on the host. A previous attempt's facts may still be auditable in that attempt, but are not automatically included in the winning attempt's input. If the bound attempt changes before the downstream handoff is fixed, reconcile/resolve it again; never mix versions.
- Subagent canonical receipt stores the first settled projection and replays it. A graph consumer freezes the particular handoff it used at admission using its existing input/checkpoint path, including the exact attempt/reference; later graph observation is not allowed to refresh already admitted model inputs. No global shadow receipt store. If the optional data cannot be resolved, keep the true failure and distinguish unavailable from known-empty; do not retry effects. An external operation that might still commit cannot become a confirmed result because the Agent or node is terminal.
- A declared noncritical dependency may be handed to its consumer with failed status and confirmed data. Mandatory dependency failure, authorization failure, and unsettled persistence are not converted into business success by the presence of useful data.

### Concrete freezing and admission rule

**Use the existing owners for both cuts.** The producer seals a *selection of confirmed facts*; the consumer separately seals *what it is allowed to use*. The cuts are not interchangeable. Do not implement either by scanning the latest rows for an execution at recovery time.

```python
# Production: a host may point at an existing committed, immutable checkpoint
# or explicit committed receipt references; the SDK does not store host facts.
terminal = await authority.read_settled_attempt(bound_attempt, principal)
selection = await host.read_sealed_selection(terminal.binding)
# selection is either an immutable reference set, proven empty, or unavailable.
# The binding identifies the invocation/node attempt and exact execution.

# Consumption: existing owner checks access and fixes this consumer's inputs.
if selection.is_confirmed and consumer_policy.allows(terminal):
    admitted = await host.admit_confirmed_refs(selection.refs, consumer.fixed_scope)
else:
    admitted = no_new_inputs()  # retain the safe original failure/gap separately
await consumer.freeze_existing_handoff(terminal.binding, admitted, safe_gap)
```

1. **Producer cut.** Record which already-committed facts the terminal handoff is allowed to use, by immutable receipt IDs or by an existing versioned checkpoint whose contents can be reread exactly. A live event cursor, timestamp, execution ID alone, or ordering of business IDs is not proof. Resolve the selection only through the existing authorized host owner. If the host has no durable cut that it can establish before handoff, run with no extension data and mark it unavailable. Do not add a universal checkpoint table for this feature, and do not make availability of optional data a condition of execution settlement.
2. **Consumer cut.** Use the existing model invocation/dependency admission path to verify each reference against the target consumer's declared scope, the authorized lineage, and the exact attempt. Forward only admitted references and a safe indication of unavailable or rejected material; do not include rejected identifiers in the model context. A failed dependency can contribute admitted facts only where the existing dependency policy permits continuation. For a durable handoff, record the accepted attempt and references in the existing parent receipt or admitted graph input. Recovery reuses the winning handoff; if concurrent builders race, both use the handoff committed by the existing owner. No extra storage write in ordinary reads or progress.
3. **No silent reclassification.** Not configured, confirmed empty, and unavailable are different. A transport timeout or an unsettled external effect does not imply an empty result. Preserve the execution error or success and record a bounded safe diagnostic for unavailable configured data. If later reconciliation finds new facts, those may be surfaced by a deliberately new handoff, never backfilled into a previously admitted model input or committed receipt.

Test by injecting a stop after a durable save but before parent receipt / graph consumer input settlement, then introduce a late record and a newer attempt. The recovered handoff must match the original sealed selection; the late record must not silently appear. Also test an exact same-attempt record outside the consumer's scope (no reference admitted), a read failure (unavailable, not empty), and a no-extension run (no added fact queries or writes). Review the actual model requests and receipts as well as trace output.

### Checks that distinguish the design from a workaround

- Compare three ordinary paths at the real entry points: Agent node without extension, Agent node with a typed host projection, and delegated child with the same projection. One projection implementation, two thin callers; no graph engine import of delegation or business modules. The default graph result bulk read does not query data.
- Simulate an Agent committing one fact then failing before the consumer receipt/input is sealed. Resume without rerunning tools, deliver that exact fact only, and leave the graph node failed. Repeat with cancellation before admission, an unconfirmed external write, denial of a child execution read, and a newer attempt while an older snapshot is being assembled. Assert no fabricated output, data leakage or mixed attempts.
- Confirm regular success uses its existing validated output and no duplicate data. Exercise a dependency explicitly allowed to proceed and one which must stay blocked. In Trace, the same renderer opens both kinds of Agent execution while the graph still owns its dependency status.

Alternatives rejected: turn graph Agents into delegated children (loses graph ownership); put data on every graph result row or in every bulk result read (duplicates state or adds avoidable I/O); map business values into lifecycle statuses (breaks dependency and recovery semantics).

## Precise behavior for model receipts, reconnect and recovery

### The actual receipt is self-explanatory

Keep one optional `data` field. Its absence, presence as a JSON object, or explicit null carry distinct meanings:

| Receipt | Meaning |
| --- | --- |
| No `data` member | No result-data extension was configured for this child. |
| `data: { ... }` | Host schema validated the confirmed result, regardless of execution disposition. An empty object is confirmed empty only if the host schema defines it that way; otherwise use the host's ordinary empty-result representation. |
| `data: null` | The extension was configured, but no trustworthy result data could be established. This is not an empty result and does not authorize repeating the action. |

No new delivery-state enum. For a configured child, render a bounded host-authored explanation next to the model-visible data when its fields or values need interpretation (for example, "needs_review means send to a person, not retry"). Bind it to the same selected schema as the projection. An optional receipt note is a presentation aid, not a second machine-readable state. Validate the `data` object before rendering and only expose the relevant child's explanation. Teach the three presence rules in the static `delegate_task` description. Verify both direct known ID and inherited default binding receive the explanation at the actual tool boundary, without calling discovery or injecting all registered schemas. Safe error channel still carries the same execution error; notes do not mask it or include server diagnostics.

### Reconnect reconstructs a view, not a history dump

1. Capture authorized lifecycle rows with their per-execution source positions. Reconstruct active operations only for live executions, up to those fixed positions. Reuse the model request projection keyed by execution/run/request. For tools, pair starts and ends using the authoritative execution and tool-operation identity (or exact call provenance already recorded), never display name, timestamp, or an unverified guessed match. When existing indexed readers cannot answer, do a bounded cold replay for that execution, not a scan on each frame.
2. Apply that baseline as a replacement on cold open or cursor reset, then use the existing cursor to apply only updates after it. A client that retains a valid baseline can resume incrementally without a new scan. Keep the node topology and activity deltas separate: a newly authorized child can appear at position zero without advancing an activity sequence. Never advance a real event position for a synthetic display update.
3. Only publish the safe identity/status/timing projection. Even content-free raw tool events can carry previews; do not copy their payload wholesale. If retention, missing provenance, or a replay budget prevents an authoritative active set, mark that member's historical activity unavailable rather than returning a misleading empty active set. Continue handling live events. A terminal execution never displays a replayed unmatched start as still running. No additional writes, polling pass or replay work for ordinary watch consumers.

**The event position is not a tool-activity cut.** A real Runtime run with a blocked tool demonstrates that the live observer sees its start with no durable execution sequence. The authorized history reader already reports the corresponding tool call as started while the execution event reader still has no start. When the tool completes, the durable event tail after the captured position can deliver both its start and finish. Reuse the existing history/Step authority for active tool facts and reconcile the stream by exact tool identity; the same start seen again is an update to that activity, not a second call. Do not introduce a synchronous event flush or a second write for progress. The history and execution positions are independent: a progress implementation must prove a safe handoff between them, or report unavailable instead of claiming a complete active set. The capture test validates the source behavior, not an implemented activity projection.

Topology needs the same ordering discipline at both normal discovery and the final discovery before the watch closes: reauthorize the child, emit its opt-in notice before forwarding that child's first source event, and leave its durable position at zero until there is a real event.

### Timeout and replay rules

Run an opted-in terminal data projection with a bounded read budget against the sealed selection. It is outside execution settlement. A late projection callback cannot update a committed handoff. Concurrent builders may read the same immutable selection, but only the existing receipt or input owner seals the outcome; losers return that outcome. If the read cannot complete, seal the explicit unavailable representation (where a handoff is allowed) without suppressing original output/error or rerunning any effect. When a committed handoff is replayed, keep its data and explanation; recovery does not re-evaluate current host configuration. The same producer seal and per-consumer reference admission apply to Subagent and graph Agent handoffs.

## Implementation and acceptance

- First prove the current admission → event → wait/receipt → recovery path. Cover both normal and native delegation and reconcile durable links after restart; review compatibility with existing observers.
- Then implement snapshot/follow/replay against existing execution observation, with lightweight summaries by default. Cover nested siblings, reconnect between snapshot and follow, duplicated/out-of-order delivery, cancellation, failed/timed-out admission, terminal child before parent receipt settles, reopen, and access denied. Include host-free tests.
- Add the smallest generic host-reporting surface only after the native path is clear. Prove two unrelated host adapters work without SDK modifications, including rejected oversized/stale writes and producer authority. Check that consumer disconnect, slow observers and optional reporting failure do not delay settlement. Verify default no-opt-in work adds no per-tool DB writes, and record read fan-out with many children.
- Verify an actual downstream can read, subscribe and attach custom milestones using public SDK APIs only. Keep any downstream implementation in its own repository. Verify the redesigned model receipt preserves final output validation, safe errors and confirmed host data through idempotent recovery.
