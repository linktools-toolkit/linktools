# Capability composition, binding and restore ownership

The complete [capability composition program](../examples/capability_composition.py)
uses the existing public APIs, an offline model, real local tools and temporary
storage. It complements [domain composition](domain-composition.md) and the
[complete MCP example](mcp-protocol-owner.md). Run it after installing through
the repository entry point:

```sh
python manage.py install --editable
python linktools-ai/examples/capability_composition.py
```

Ordinary application calls do not need a separate manager, producer, adapter,
or context per capability. Runtime injects the resources; each capability owns
its SDK hooks and the original execution and persistence owners retain their
authority. The Task-to-Agent operation boundary is described below.

## Declaration to execution

1. `RuntimeFeatures` holds host registrations. `capability(value, *, id=None,
   revision=1, config=None, scope="runtime")` accepts native SDK capabilities,
   including native combined and wrapper capabilities. Agent scope is explicit.
   Runtime scope is current host policy, not another Agent-selected contract.
2. `await features.resolve()` produces an inspection-only
   `RuntimeFeaturesResolution`. `AssetCapability` supplies current declarations
   and version references for that call. Pass the original declaration to Runtime
   to transfer Asset ownership, or `features.borrow()` to share a live source
   whose external owner initializes and closes its store. Every kind and loader
   slot remains current; prior resolutions do not freeze later reads.
3. `AgentCompiler.compile` applies Agent selection and authoring defaults.
   `bind` creates the resolved `AgentBindingContract`, including admitted native hook
   references (`kind`, `id`, `revision`). It is the execution
   meaning used for admission, not a second mutable declaration catalog.
4. Runtime selects the execution's principal, captured inputs, Memory scope,
   resource versions and enabled persistence guarantees. It binds native
   run-local services and tool wrappers. This composition must preserve the SDK
   effective run instance, wrapper hooks and ordering.
5. Restore validates saved contracts and materializes their retained meaning.
   It does not rewrite retained tool results or effect receipts. New model steps
   and calls apply the admitted Agent selectors and current filter to today's
   business tool, MCP and Skill source. Native hooks resolve for each new run.
   Current Runtime policy and admitted effects have different owners and lifetimes.
6. The producer drains and settles its execution before releasing owned
   resources. Closing Task, an observer or a metric recorder is not equivalent
   to closing the Agent producer or its borrowed Persistence.


Opened Workspace roots and permission policies, AssetStore owners and Execution
write buffers remain host resources. Removing their capability declaration does
not close an in-use resource; replacing a physical owner on a running Runtime is
rejected rather than silently using the previous resource. Tool, MCP, Skill and
native hook declarations remain live within those resource boundaries.


## Responsibility matrix

Paths below are relative to `linktools-ai/src/linktools/ai`. They describe
existing owners and the boundary to retain, rather than prescribing file moves.

| Area | Declaration / resolution | Binding and execution | Durable fact / close owner | Remaining boundary work |
| --- | --- | --- | --- | --- |
| Asset / Skill | `capability/_asset.py`, `_declaration.py`, `_skill_source.py` resolve current declarations and selected Asset versions; `agent/_compiler.py` owns selectors | `capability/_skill.py` discovers current allowed Skills and reads each selected version; Workspace mounts are prepared at run start | Runtime initializes and closes the store declared by `AssetCapability(store)`; a borrowed live source keeps its store under the external owner | Keep current reads separate from retained tool observations; do not add a second frozen-resource lifecycle or expand sandbox access during discovery |
| FileSystemCapability / Shell | `capability/_filesystem.py`, `_shell.py` supply tool declarations; Runtime captures Workspace and selected names | Capabilities own tool arguments/results and retry feedback; `runtime/_agent_executor.py` binds the shared Boundary and backend | Workspace owns logical paths, physical deployment, process trees and quiescent close; execution owns authorization and effect facts | Audit contribution/binding adapters together; do not move OS isolation or effect authority into a tool capability |
| Memory | `capability/_memory.py` declares native tools; Runtime captures the host scope | Capability owns model tools and SDK adaptation; `memory.PersistentMemoryStore` owns admitted-scope storage operations, versions, capture/seed and mutation receipts | Persistence owns record/object transactions; the execution retains its admitted Memory scope; current declarations determine available tools | Keep admitted scope separate from current tool discovery; do not resurrect removed tools from historical defaults |
| Planning | Agent/invocation `planning` enables the tool separately from `allow_tools` | `capability/planning.py` owns the supported `write_plan` surface; `capability.planning.PlanningStore` owns the native store contract and plan projection | `persistence.planning.PlanStateStore` owns plan state and optimistic transactions; `_local.py` selects the session/execution owner for each run | Runtime injects one run-resolved store; capability owns conversion and mutations, Persistence owns transactions; model plans, execution plan mode and Task DAGs remain separate |
| MCP | `MCPServerSpec` resolves from the current source under admitted Agent selectors; Asset owns referenced resources | `capability/mcp.py` owns discovery, schema feedback, protocol errors and client cleanup; `runtime/_mcp.py` owns model names, original-name routing, selectors, fixture and Boundary wiring | Native protocol client owns connection cleanup; Workspace owns transport processes; execution owns budget, authorization and effect records | Keep this division; moving model names alone does not justify another public API or registry |
| Subagent | Agent compilation pins selected child contracts | `capability/_subagent.py` exposes tools through the existing delegate; `runtime/_subagent.py` owns child start/wait/cancel and inheritance | The execution producer owns parent/child identity, recovery, budgets and drain | Preserve the narrow delegate; capability must not become another execution engine |
| Execution / Checkpoint / Trace | Execution defaults select history and checkpoints; `TraceCapability` declares observation; native `StepPersistence` supplies capture and recovery hooks | Runtime assembles run-local Conversation and Trace services, supplies `TraceRun` through `AgentContext`, and adapts the built-in StepPersistence to short atomic node boundaries, with a fresh native run ID per attempt; `AgentRunCapture` supplies shared recorder context | Conversation and Trace persistence own their records and commits; Runtime creates and closes the default StepStore adapter over Persistence's Execution SQL context, while an explicitly supplied StepStore remains caller-owned. StepStore persists native snapshots; execution owns fencing, tool effects, checkpoint references and terminal confirmation | Capability hooks may be grouped; do not add a second checkpoint writer or recovery authority |
| Session | `capability/_session.py` is a host declaration, enabled by default | Runtime consumes the declaration; `SessionService` owns session create/resume and admission | Conversation owns session metadata/context and its durability | Retain the declaration/service distinction; Session is not another model tool or a second history store |
| ReferencedInputs / ToolResults / RunCallbacks / PydanticToolControl | Native capabilities participate in explicit Agent selection or current host policy as appropriate | Existing capability classes own their SDK hooks; execution supplies context and the shared tool boundary | Inputs, result objects, output retention and the current run keep their own lifetime | Keep open native/custom extension, effective run instances and callback scope; do not replace them with an internal-type allowlist |
| ToolResponses | Host fixture is declared once at Runtime scope | Execution validates admitted definitions and replays recorded responses without a live MCP client or live result callbacks | Asset owns fixture bytes and versions; execution saves the admitted reference, while the fixture borrows its reader | Keep fixture validation separate from protocol discovery and live external effects |
| Custom persistent capability | `RuntimeFeatures.capability` records its id/revision and commit declaration | `CapabilityPersistence.bind_persistence` creates a run-local binding; Persistence supplies the writer | Persistence owns atomic callback transactions, receipts and configured partitions; host owns borrowed buffers | This is not a cross-worker Python callback queue; do not infer durable replay of uncommitted owner-local callbacks |
| Compaction / repository instructions | Current rules and explicit compaction policy feed execution | Context projection and model-request hooks remain separate from provider identity and raw history | Execution owns requests, usage, budgets and retained history; Asset owns source rules | Clarify capability projection separately from authoritative model facts; no observation-layer dependency on an SDK producer |
| Metrics / Evaluation / Task | Metrics is independently usable; Evaluation declares Task targets; Task owns DAG declarations | Evaluation reuses Task; an Agent node calls the original Agent producer | Each producer owns its recorder; Task owns scheduling/graph recovery; Persistence owns shared transactions | Optional metrics cannot change execution truth; ordinary Task and Evaluation must not activate an Agent producer |

## Capability-owned tool guidance

An agent-scoped capability can extend `BaseCapability` and implement
`get_tool_usage()` alongside its tools and ordinary instructions. Return a `ToolUsage` section with a title, an optional multi-line description,
and short usage notes keyed by the exact registered tool names. Register the capability normally: there is no
prompt argument or Feature configuration key for notes.

```python
from linktools.ai.capability import BaseCapability, ToolUsage


class EvidenceCapability(BaseCapability):
    id = "evidence"

    def get_tool_usage(self) -> ToolUsage:
        return ToolUsage(
            title="Evidence",
            description="Read the evidence and its attached materials.",
            tools={"read_evidence": "Use the exact evidence ID from the evidence list."},
        )


evidence = EvidenceCapability()
# Register read_evidence using the existing tool registration.
features.capability(evidence, scope="agent")
```

Without Runtime, the native Agent receives the capability's notes unchanged.
Runtime includes notes from eager capabilities only for selected, immediately
available tools, and omits sections with no visible tool notes. Put any directory of callable IDs and their descriptions in `description`, as
Skill and Subagent do.
Put tool-specific guidance in `tools` so it can be filtered. Extend the native `get_instructions()` via `super()` for
ordinary instructions; these remain separate from tool notes. Built-in SDK
capabilities share this base without moving their ownership or lifecycle into it. Skill and Subagent share the same prompt assembly; preloaded
Skill bodies remain separate. This does not change tool schemas. Keep parameter and result
contracts in tool definitions.

## Tool identity borrows a run-local association

The execution recorder associates accepted tool calls with model request
sequences. Runtime binds that association to the current callback scope only
when Trace is active. Tool identity reads the scope, not a Trace instance or
its storage; without an association the sequence remains absent. A restored
deferred tool reuses the original request sequence. Trace still owns emission
and explicit flushing, not tool identity or tool effects.

## Model request facts are not optional metrics

The model-request capability remains installed when `metrics=None`.
The execution producer supplies one run-local `ModelRequestJournal`, seeded
from the retained model-interaction sequence. This allocates request identity
and timing once; it is not a second durable store. History, request events and
optional metric observations consume those same facts.

| Responsibility | Existing owner and boundary |
| --- | --- |
| Request preparation, provider attempts, usage and budget | Agent execution and its model-request adapter, including the prepared-input publication boundary; not the metric recorder |
| Logical request identity and completion | The shared request journal; an output retry gets a new request without changing the prior request's completed outcome |
| Retained interactions and request events | The existing run recorder and execution event sink, under their configured persistence guarantees |
| Optional `Observation` construction and delivery | The model-metric projection borrows the recorder, preserves request identity and derives measurements without mutating authoritative usage |
| Externally dispatched compaction requests | Their dispatch owner supplies the request fact and owns budgeting; the reporting callback does not dispatch or budget the request again |

Completion fixes the request fact and hands it to the history/event owners
before calling the optional recorder. Metric rejection or an ordinary recorder
exception does not rewrite that fact. Cancellation still propagates: a request
already completed successfully can be followed by caller cancellation or a
failed event publication. A successful request fact is therefore not a promise
that the enclosing execution or cleanup succeeded. Required preparation,
history and event failures must not be treated as best-effort metric failures.

Disabling automatic metrics omits optional observations and their metric
metadata, not the request lifecycle, budget handling or configured interaction
capture. Provider/recorder construction and close remain the existing
[automatic Metrics ownership contract](storage-caching.md#automatic-metrics-providers);
there is no second journal, event bus, callback queue or required application API.

Existing contract coverage is in
[`test_model_metric_projection_boundary.py`](../../tests/ai/test_model_metric_projection_boundary.py)
(no recorder, acceptance, rejection, projection failure, delivery failure and
cancellation, for ordinary and externally dispatched requests),
[`test_model_metric_trace_link.py`](../../tests/ai/test_model_metric_trace_link.py)
(shared identity and no-metrics retry lineage), and
[`test_model_request_lifecycle.py`](../../tests/ai/test_model_request_lifecycle.py)
(prepared-input publication, completion handoff and distinct output retries).
These obligations concern request truth; they do not turn optional metrics into
a recovery authority or imply that every backend has been verified.

## Inspecting task state from an evaluation

Use the task owner for task state. An evaluation owns trial selection, score
rules, and report publication; it does not decide whether a graph exists or
whether the caller may read it.

| Evaluation read | State it needs | Boundary to preserve |
| --- | --- | --- |
| Report preview | Trial outcomes, scorer status and sequence, authorized evidence and usage | Preview does not publish a report. The scorer usage pass uses lightweight inspection; trial/evidence paths retain full graph reads where their contracts require them. |
| Human score submission | Distinguish a graph not yet published from a graph already present and settled | Preserve prepublication scoring, authorization, and concurrent settlement. Do not turn absence into successful readback. |
| Current trial list | Graph status and the subject execution identity | The current strict read denies a missing graph without asking host policy about a fabricated resource. Optional inspection can ask host policy when no graph exists. Do not interchange these paths merely because their projections agree for an existing graph. |
| Evidence or recovery | Authoritative definitions, bindings, and retained outcomes as required | Keep the full read when callers actually consume these fields. Recovery authorization does not replace the producer's admitted execution identity. |

In both SQLite layouts, a one-trial list decoded two node definitions, while
optional inspection decoded none and returned the same existing graph state.
That comparison does not make the substitution valid: a test policy that
rejects inspection of an absent graph distinguishes the two read paths.
Any lower-cost strict read must keep the Task domain responsible for
authorization and preserve missing, denied, and existing-resource behavior.
Do not duplicate the authorization check in Evaluation.

## Public calls exercised by the program

| Call | Meaning, defaults and result | Ownership / failure |
| --- | --- | --- |
| `AssetCapability(store)` | Declare the Asset source in `RuntimeFeatures` | Runtime initializes and closes the store. For an externally shared source, its owner initializes the store before use and closes it after every borrower finishes |
| `features.resolve()` / `features.borrow()` | Resolve returns inspection-only `RuntimeFeaturesResolution`; borrow returns a live `RuntimeFeaturesSource` accepted by Runtime | Each resolution reads current registrations and loader slots with per-read Asset integrity. Borrowing transfers no resource ownership; a source revision change does not invalidate it |
| `FileSystemCapability(workspace).prefix_tools("files")` | Native SDK wrapping changes model-visible names, not logical Workspace path or original tool policy | Runtime binds the backend and closes its owned resources; the declaration is reusable |
| `MemoryCapability(scope="default")` | Host declaration supplies Memory tools for ordinary new runs; selected tools still follow the Agent's tool policy | Runtime resolves the admitted scope. Per-call `memory_scope` is not a user parameter |
| `defaults["execution"]["retain_history"] = True` | Retains committed model context used by retries and later turns | It does not enable all Checkpoint/Trace guarantees implicitly |
| `SessionCapability(checkpoints=True)` / `TraceCapability()` | Enable durable checkpoints and execution evidence for authorized SQL turns independently | A trace does not grant interrupted-turn recovery; a saved checkpoint alone does not demonstrate crash recovery |
| `persistence.create_step_store()` | Opens an adapter for the same Persistence owner's Step checkpoints | Keep Persistence open while reading and close the adapter when done |
| `session.start(prompt, planning=True)` then `turn.wait_final(timeout_seconds=...)` | On an authorized SQL Session, planning exposes `write_plan` even with empty ordinary tool selection | The host creates the Session before starting a turn. A wait timeout does not terminate the producer |
| `runtime.executions.get(execution_id)` then `source.retry(prompt, idempotency_key=...)` | Gets the retained execution and starts a retry using its admitted semantics | Reopen must provide the required current definitions/resources. The example demonstrates retained Memory, not arbitrary removal of every capability |
| `execution.transcript(include_content=True)` / `execution.model_interactions()` | Read producer-owned history and model facts | Trace/retention policy still determines what exists; observers do not own the producer |

The resource scenario actually invokes `load_skill`, wrapped `list_files` and a
local `run_command`. It changes an authoring resource only after Runtime has
opened, then proves that an earlier resolution retains old bytes while a new
resolution and Skill calls see current bytes.
The native host hook remains active even when Agent-selected capabilities are
empty. The Memory scenario writes real state, closes Runtime, opens a host with
no Memory declaration and checks a fresh run has no Memory tools. It then adds
Memory to that same live source and retries the original execution using current
tools and the original admitted scope, rather than the new host default. The Planning
scenario sends only `content` and optional `status` per item to the real tool.
It reads the authorized turn with its Session and turn IDs, waits for independent
Trace publication, and checks the Step checkpoint from the same Persistence owner.

These examples do not exercise a killed worker, unknown external-effect
outcome, rejected authorization, cleanup retry, Subagent recovery, custom
persistent callback recovery or every native extension hook. Their regression
tests remain necessary; a successful example does not replace them.

## Task to Agent: complete current integration surface

`AgentExecutionPort` is exported from `linktools.ai.runtime.agent_execution`
and reachable as `Agent.execution_port`. Task uses its public operations;
underscore-prefixed producer collaborators remain private. Task currently
consumes the following paths:

| Consumer path | Current operation / result | Contract that a narrower boundary must preserve |
| --- | --- | --- |
| `Task.from_agent`; `AgentTaskRunner` construction | Read `binding_contract.agent_spec` and `binding_contract` | Capture declaration identity, planning/thinking defaults and the full binding once; do not recapture per operation |
| `TaskEngine` and runner binding | `validate_persistence(persistence)` → None | A matching database URL does not replace shared ownership; reject a closed producer before work |
| Admission input | `canonicalize_files(files)` → tuple; `materialize_input(prompt, files=())` → canonical input | Canonical Workspace-relative paths, original tenant and the existing captured content boundary |
| Durable binding validation | `resolve_contract(contract)` → `AgentBindingContract` | Preserve the admitted Agent, hooks and child contracts; new business/MCP calls and Skill reads use current candidates within the recorded selectors |
| Start and get | Overridable `start(...)` / `get(execution_id, principal)` → `Execution` | Original principal, output contract, correlation, graph budget scope, invocation-capture requirement and dependency hold |
| Invocation capture | `record_invocation(execution_id, invocation)` → None | The producer selects its optional capture owner; persist Task-to-execution capture before releasing the handoff obligation |
| Authorized reads | `inspect`, `result`, `result_payload_size`, `wait`, `list_children`, `budget_usage` | Existing authorization and exact producer service. Port `wait` returns `ExecutionResult`, not the observer's `WaitResult` |
| History and live observation | `capture_model_interaction_cutoffs`, `read_model_interaction_updates`, `read_model_interaction_metadata`, `subscribe_model_interactions`; `watch_tree` | Authorize and observe through the same selected producer for each stream, with root/child routing, cursors, readiness and stream cleanup |
| Task execution handle | `get(execution_id, principal, cancel=...)` with Task-owned cancel callback | Node cancellation must also settle the graph. Omitting the callback loses graph-aware cancellation |
| Cancellation | `cancel(execution_id, CancelExecutionRequest(principal, key, force))` → `CancelExecutionResult` | Graph settlement distinguishes confirmed, unconfirmed and unknown effects; observer cancellation does not imply producer cancellation |
| Retention | `acquire_dependency_hold(..., tenant_id, hold_id)` → bool; release → None | Keep tenant-scoped hold identity and the boolean acquisition result; release uses `release_dependency_hold` |
| Terminal handoff | `request_terminal_handoff(..., tenant_id, terminal_commit=False)` → None | Forward the terminal flag and keep existing holds/readback. A missing producer only permits already-settled, durable no-op cleanup under the existing checks |
| Recovery | `owns_execution(execution_id, *, tenant_id)` → bool; `recover_bound_execution(record, *, recovery_operation)` → `ExecutionRecord` | Task validates the graph/node binding and recovery actor; Agent resumes the original execution identity under current fencing |

The producer service and execution-handle binding may remain distinct internally.
The port's read/control methods delegate to its selected service; handle and
history operations use its execution binding. Task calls public port operations
rather than inspecting those private collaborators. Start/get overrides remain
independent; custom get implementations must accept the Task cancellation callback.

Borrowing compatibility is validated by the existing port before Task engine
initialization and before Agent-node binding. `validate_persistence(persistence)`
requires the exact Persistence object used by the producer, then checks producer
availability through its existing execution operations. A different owner raises
`RUNTIME_SERVICE_MISMATCH` before any availability check; a matching owner retains
the producer's existing closed-state error. Validation neither binds a new
resource nor transfers ownership. An equivalent database or an open Persistence
alone does not make a closed Agent producer usable.

Invocation capture is selected inside the existing port. It passes the original
execution ID and `TaskNodeInvocation` to the producer's `InputCaptures` when
configured, and is a no-op otherwise. It neither re-resolves admission nor
changes the invocation principal. Failure or cancellation propagates to the
existing Task handoff logic; returning from this operation is not permission to
release the hold early. The port keeps the optional capture collaborator private. Ordinary application
calls do not change.

### Current operation boundary

The port now exposes read, control, retention and history operations together
with graph-aware handle construction. Task does not need direct service or
execution-binding access for these paths. This boundary preserves the original
producer, authorization, tenant-level holds and cancellation settlement; it adds
no separate lifecycle or durable state owner.

Ordinary `Task.from_agent` and Runtime composition remain unchanged. Broader
capability and recovery work is separate from this operation boundary.

## Planning store ownership

`from linktools.ai.capability.planning import PlanningStore` is the durable native
PlanStore adapter. Construct it with a `persistence.planning.PlanStateStore`, which receives an
existing `StateStore`, namespace, tenant, `owner_kind="session"` or `"execution"`,
and owner ID. It supports the native
get/set/add/update/remove operations and `get_plan()` for the committed plain
items and revision. The state store is borrowed; no additional close or context
manager is introduced. The caller keeps Persistence alive while using the store.

Ordinary applications continue to use `agent.run(..., planning=True)` or the
existing Session methods. Runtime selects the admitted session/execution owner
for each run and injects the resulting PlanningStore. Capability code owns native
item conversion and model-correctable feedback; Persistence owns durable plan
projection and transactions. The shared `core.planning.PlanItem` is a vendor-neutral
value, and Persistence never imports the SDK. Storage
errors are not converted into model retries. The existing plan key, payload and
optimistic transaction/readback semantics are retained, so same-version reopen
uses the original plan rather than creating another authority. This does not
move execution plan-mode permissions or Task scheduling into Planning.

## Memory persistence composition

`MemoryCapability(scope="default")` remains the ordinary declaration. Runtime
selects the admitted execution scope and persistence route, then borrows a
`memory.PersistentMemoryStore`; applications do not need an additional manager
or context manager. The adapter borrows `MemoryRepositories` and `ObjectStore`,
with explicit namespace, tenant, execution, memory scope and retention inputs.
It does not own or close those resources.

`capture()` reads a consistent scope and preserves content versions.
`seed_capture(capture)` restores those versions into the selected scope once per
path. Each seed and its receipt commit atomically; retrying a partial seed uses
the original receipts and does not undo later writes or deletions. Imported
executions use isolated scopes; recovery retains the admitted principal and
scope. For standalone use, the host supplies a custom Harness store through
`AgentContext.services` with `AgentServices().with_service(MEMORY_STORE, store)`
and selects tools with `MemoryCapability().for_tools(...)`.
Implementing only read/write does not provide consistent capture support.

Persistence owns record CAS, transaction boundaries and the operation ledger.
The memory adapter owns the SDK mutation projection of that ledger, not a second
receipt store. Unknown outcomes remain unknown until the original operation can
be read back or replayed. Capability does not import this adapter: persistence
contracts already depend on Agent and execution values that use capability.

For a host that already owns Persistence, the adapter can also be used directly:

```python
from linktools.ai.memory import PersistentMemoryStore
from linktools.ai.persistence import PersistenceDomain

memory = PersistentMemoryStore(
    persistence.memory,
    object_store=persistence.object_store(PersistenceDomain.MEMORY),
    namespace=persistence.namespace,
    tenant_id=persistence.tenant_id,
    execution_id="execution-1",
    memory_scope="notes",
)
captured = await memory.capture()
restored = PersistentMemoryStore(
    persistence.memory,
    object_store=persistence.object_store(PersistenceDomain.MEMORY),
    namespace=persistence.namespace,
    tenant_id=persistence.tenant_id,
    execution_id="execution-2",
    memory_scope="capture:execution-2",
)
await restored.seed_capture(captured)
```

The caller chooses an isolated destination scope for imported input. With
`transient=True`, the adapter additionally isolates scope identity by execution;
the host must supply the corresponding working object store for referenced
content. Ordinary memory text stays with the Memory state owner regardless of
size. Capture preserves source versions, while subsequent writes derive
destination versions. A changed capture for an already-seeded path conflicts rather than overwriting the prior
receipt. Malformed records or receipts fail integrity checks; storage errors
and cancellation propagate. A caller retrying an uncertain mutation must retain
its original operation identity. This adapter does not add automatic rollback
or a whole-capture transaction.
