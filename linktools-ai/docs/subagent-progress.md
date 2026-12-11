# Native Agent progress and recorded tool data

Status: #387 draft. Lifecycle capture, opt-in descendant discovery, native delegation, and shared-store recording for TaskGraph-owned Agents are implemented. Cold active-operation capture is supported. Cross-store effect recovery and graph-consumer admission remain design scope.

## Ownership

- **Agent execution** owns identity, lifecycle, model and tool activity, and optional recorded data. It is the same execution abstraction for a delegated child and a graph-owned Agent.
- **Tools** own their business effects and committed receipts. They do not know which Agent records which fields. Existing tool signatures and their ordinary model-visible results stay unchanged.
- **The host** authors recording rules and decides what is safe to expose to the intended consumer. The SDK validates and persists values without interpreting business categories.
- **Delegation and TaskGraph** own their separate admissions, cancellation, retries and handoffs. A graph scheduling dependency is not model input unless its versioned input contract explicitly admits that result.
- SDK execution status, formal model output and host data are independent. Do not derive SDK status from host data or rerun a tool because optional data is unavailable.

## 1. Configure named recording rules

Register each rule through the existing `RuntimeFeatures` declaration source. A rule has a named `id + revision`, a schema for one JSON value, a schema-valid initial value, and pure updates keyed by registered tool identity. Each update takes the previous value and a confirmed tool receipt and returns the next value. The receipt can identify a committed artifact, for example; it is not a model-authored assertion. Handlers perform no business writes or network calls and cannot mutate other fields. Rules should record small useful values and references, not artifact bodies, raw inputs or credentials.

```yaml
record:
  artifact_refs:
    id: saved_artifact_refs
    return: failed
  counts:
    id: completed_item_counts
    revision: 2
```

In `AGENT.md`, each `record` key becomes a top-level `data` field. The nested `id` identifies the host-registered rule; it is neither the Agent ID nor the output field name. Each distinct key has exactly one writer and schema; do not flatten, deep-merge or apply override priority. Reject duplicate keys when reading configuration, before a parser could overwrite one. A rule can subscribe to several tools and the same committed tool result can update several independently owned fields. Single and multiple rules use the same map shape. Omit `revision` for revision `1`, never “latest.” Set `return` to the terminal outcomes that should receive this field (`succeeded`, `failed`, `cancelled`); a single value (for example `return: failed`) and a one-element list (`return: [failed]`) are equivalent, and omission includes all three. This filters the handoff only, never the storage writes. Omit `record` to disable recording; no handler or recording I/O when absent, nor for an unmatched tool. A missing configured rule fails admission rather than silently disabling it. Each new execution binds exact revisions and field descriptions; recovery must use that binding. A recorded field's top-level null is reserved for unavailable; valid empty values are declared by its schema (for example, a list can start at `[]`). Nullable properties inside a value are unaffected.

Agents without an input contract keep the standard `delegate_task(task, id?)` call. Omit `id` to inherit the current configuration when available. Workspace-relative `files` are exposed only when the host enables file transfer on `SubagentCapability`.

An Agent with `input_schema` has one dedicated tool, not an additional generic route. For example, `summarize_document/AGENT.md` can declare:

```yaml
input_schema:
  type: object
  properties:
    document_id:
      type: string
      description: ID returned by the document listing.
  required: [document_id]
```

The parent calls `delegate_task__summarize_document(task="Summarize the findings", document_id="doc-42")`. The child receives the task and the validated JSON as separate content parts. The SDK reserves `task`, `id` and `files`; declarations describe named fields, not rules about the outer tool object. The child preserves the same authorization, execution, and return contract: `output_schema` validates final output and named `record` rules supply optional `data`. Neither is a model-supplied argument. Recovery uses the admitted schema and original tool receipt.

## 2. Apply updates at each tool's durable settlement

1. Run the tool using the normal execution-bound identity and existing effect policy. Only an authoritative committed receipt may contribute recorded data. An exception, provisional output, timeout or a start event is not a commit.
2. Resolve matching rules from the admitted Agent binding. For each matching field, calculate and validate the next value. Persist all confirmed changes from that operation at the existing tool receipt/checkpoint settlement boundary; use its stable operation identity to apply the result at most once. Store the current values or reusable references to them with the existing owner, not in both a new journal and a state table. A successful tool return does not wait for a second best-effort recording call. There is no per-frame write and no work on the unmatched path.
3. For concurrent completions, use the existing settlement order and optimistic revision check. On a write conflict, read the winning state and recompute only the pure updates; never rerun the effect. Updates in the same call are independent; one unresolvable field remains unavailable without discarding other confirmed fields or changing the business tool outcome. No parallel callback can mutate a sealed handoff.
4. If the business effect commits in another store, use the existing tool operation and an immutable authoritative receipt for that operation to reconcile before settling the SDK side. If the effect is already committed, reuse it; when the effect is unknown, consult the authoritative store, not a mutable “latest” scan, and do not resend merely to fill a field. If no trustworthy outcome is available within the existing settlement budget, record/show the affected field as unavailable. Do not add a distributed transaction or claim a second store is atomic. Finalization never waits unboundedly for optional recording.

The same rule is applied after every matched, confirmed result while the execution is running, not reconstructed from transcript or progress events when it ends. Restore reuses persisted values and reconciles only interrupted operations using their existing receipts. Explicit tool idempotency and business uniqueness remain the tool owner's responsibility; deduplication by tool operation identity does not equate distinct tool calls.

## 3. Seal and deliver the result

The terminal handoff freezes the eligible recording version for the exact execution/attempt. Already settled receipts are replayed as committed; later writes, later attempts, and late reconciliation after sealing cannot revise that handoff. Unknown outcomes remain unavailable, not empty. Independently verify that the caller can consume the selected references before committing the existing parent tool receipt or graph input checkpoint. No double recording or shadow handoff table. Do not surface rejected references or treat denied data as positive/empty evidence.

| Model-visible field | Meaning |
| --- | --- |
| `execution_id`, `status`, `error_code` | SDK-owned facts for an actual execution. `status` uses uppercase values such as `FAILED`; the `return` declaration uses lowercase values such as `failed`. |
| `error` | A safe message on the existing failure/cancellation channel, not a nested error object. A rejected call does not fabricate an execution. |
| `output` | Successful formal output validated by the existing `output_schema`. Its validation and retries do not consume or manufacture recorded data. |
| no `data` member | Recording was not configured, or no configured field is selected for this terminal outcome. |
| `data` object | Per-key confirmed and authorized values; a proven empty collection is valid. A null field is configured but unavailable. |
| `data: null` | The configured recording as a whole could not be established; not permission to retry. |

Example: a failed execution can return `{"execution_id":"<child execution ID>","status":"FAILED","error_code":"MODEL_UNAVAILABLE","error":"<safe message>","data":{"artifact_refs":["<committed reference>"],"counts":null}}` with no `output`. A bounded explanation from the admitted rule describes only the fields in that receipt, so a parent can understand them when using a known ID or an inherited definition without discovery. Record rules and their explanations are not injected wholesale into the prompt. Do not transfer progress logs, raw payloads or arbitrary host diagnostics. Remove superseded new receipt concepts (delivery/partial result); keep only required historical reading behavior. Existing generic batch-tool contracts are out of scope.

## 4. Reuse for graph-owned Agents

Bind recording on the resolved Agent execution, not in the delegation adapter. TaskGraph keeps its DAG, attempt, retry and failure policy. Graph UI opens progress from the authorized execution attached to the selected node attempt; there is no execution to open before launch. For business input, only read the recording of the exact authorized attempt a declared consumer needs. Keep ordinary bulk result and success-only output reads unchanged. A failed attempt can contribute confirmed data only if existing dependency policy permits continuing. Freeze the accepted refs/version in the existing graph input checkpoint, not at UI read time. No reclassification of the node as successful, no mixing attempts, and no use of mutable latest pointers. The graph's status and Agent execution status may differ and remain separately visible.

## 5. Live progress and reconnect

Keep current `watch()` and `wait()` behavior. Pair `Execution.capture_progress()` with the opt-in `Execution.watch_progress(cursor=capture.cursor)`. Capture exposes authorized execution views and per-execution source positions, not a global snapshot or an activity list. Progress yields ordinary content-free tree events and `ExecutionDiscovered` notices; a notice never moves the source cursor. Durable parent/child/invocation lineage is authoritative; broker notifications only wake discovery. A newly admitted child can appear before its first source event: reauthorize it, deliver the topology notice ahead of its first event including during final discovery, and do not increment the child's position to create the notice. Do not add a topology/event table or change existing default event shapes.

On initial load or after an invalid cursor, replace the client baseline with `capture_progress()`. Its `active` entries carry the current execution and Agent run, with separate model-request and tool-call lists. An empty list means no active operations in a covered source. Missing, ambiguous, or paginated Step history is reported as unavailable (`None`), never as an empty list. The cold path reauthorizes each selected execution and reads one current-run Step metadata page for up to 16 active nodes; later nodes still carry lifecycle and a cursor, with their activity marked unavailable. No transcript content, provider responses, or tool receipts are read to populate the baseline. The page/read-count limits are not an SQL scan bound across storage engines.

Merge model requests by `(execution_id, agent_run_seq, model_request_seq)` and tool calls by `(execution_id, agent_run_seq, call_id)`. The tool identity is recorded run-local provenance, not a name or clock match. A provider retry remains part of one logical model request. Upsert overlapping starts, settle finishes by identity, and retire unmatched starts at terminal execution state. A buffered tool start can lack a durable execution event sequence during capture even if Step already records it. No synchronous tool-event flush is required. Resume an already-retained baseline with its last cursor without capturing again. The opt-in stream omits tool previews and delegated result bodies; ordinary `watch()` is unchanged.

Host business progress can read or subscribe to authorized recorded summaries; it is not a model input and does not rewrite the parent receipt. Where host-defined milestones need shared live/replay delivery, use an opt-in host-bound path backed by the existing observation owner and monotonic identity. Do not add a generic model progress-writing tool or extra ledger. UI/SSE and offline Trace are adapters over the same execution facts. Keep milestone support separate from settlement and prove two different host consumers before exposing new public write APIs.

## 6. Implementation and acceptance

1. **Record declaration and runtime.** Three Agents share one real registered tool: no record, one rule, and two independent rules (including two fields fed by the same tool). Verify emitted tool schemas/arguments are unchanged, missing or duplicate bindings fail admission, revision omission binds 1, recovery retains the original revision, and unconfigured/unmatched paths add no recording reads or writes.
2. **Settlement and recovery.** In real Memory/SQLite paths exercise concurrent different calls, duplicate replay, durable effect then interruption before SDK settlement, outcome unknown, failed field independent of other fields, and successful/cancelled/failed Agents including turn and retry exhaustion. Confirm no duplicate business effect, no lost committed update, and the same parent receipt after restart. Cross-store behavior requires a proven authoritative receipt contract; if there is none, demonstrate unavailable rather than claim recovery.
3. **Downstream integration.** At the actual delegated tool boundary and real graph dependency admission, admit only the allowed exact attempt's refs. Insert a late same-attempt record, an unauthorized same-attempt reference, and a newer attempt at the interrupted handoff; none may alter an already selected/committed handoff. Test required dependency remains blocked and noncritical allowed dependency can contribute confirmed data. Prove three data shapes (omitted, confirmed including empty, unavailable) in actual parent-model receipts, with known and inherited IDs and without rediscovery.
4. **Progress.** Verify no-event nested admission, authorization revocation and final discovery, resume on a mid-tool disconnect without duplicate start/finish, expired cursor with incomplete history, bounded read fan-out and no settlement delay from a slow viewer. Default watch remains unchanged. Prove public SDK-only downstream subscription and replay.
5. **Closure.** Review all above with exact head, focused regression and required CI before Ready/merge decisions. Downstream then pins the official SDK and verifies its own durable save/handoff and UI in the assigned environment; local probes do not establish deployed acceptance.


## Recording I/O

With the same storage backend, tool and verified result count, compare a baseline without recording, an unconfigured Agent on the new runtime, a configured but unmatched tool, and a matched tool with one or several fields. Track SELECTs, writes and transaction commits separately for tool completion and terminal handoff. Matching adds persistence I/O: all fields from a tool receipt share one aggregate mutation, not per-field SQL, and the same commit as that receipt. The default and unmatched tool paths add no recording reads/writes. A handoff with no field selected by `return` does not read recorded data; an authorized, eligible handoff may. Distinguish warm and cold paths, retries and logical bytes from SQL counts. Verify locally with SQLite; use the actual downstream DAL before making production latency claims.
