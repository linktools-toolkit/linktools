# Runtime-wide capabilities

The [complete capability composition program](capability-ownership.md) uses
offline models to invoke real tools, inspect captured Skill resources, reopen
admitted Memory, and compose native hooks, Planning, Session and Trace. It also
maps declaration, execution, persistence and resource ownership.

`RuntimeFeatures.capability(capability)` registers a native
Pydantic AI `AbstractCapability[AgentContext[AppT]]` as host policy. The same
`features=group` argument to `Runtime.open` supplies both Agent-selected
behavior and Runtime-wide policy; there is no separate registration system.

```python
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.runtime import Runtime
from linktools.ai.persistence import Persistence

# GlobalRateLimit is owned by the application; see the executable example below.
quota = GlobalRateLimit(
    quota_key="provider-project-a", rpm=60, tpm=60_000, token_reservation=4_000,
)
group = RuntimeFeatures("application")
group.capability(quota, id="host.rate-limit")
group.model("default", binding)
group.agent("default", allow_capabilities=())

async with Runtime.open("application", storage=storage,
    features=group,
) as runtime:
    ...
```

Use explicit `scope="agent"` for Agent-selectable, versioned behavior:
`allow_capabilities` and `RuntimeFeatures.filter` select the capability, and its
contract participates in Agent bindings. The default Runtime scope bypasses
both selectors. Runtime-scoped policies are
applied to direct Agent runs, Sessions, delegated Agents, Agent-backed Tasks and
resumed/recovered runs. Plain Python Task bodies and external SDK calls do not
pass through these hooks.

## Tool retries and persistence

`RuntimeFeatures.tool(function)` declares a replay-safe tool by default. The
application must make repeated calls with the same arguments safe; this does not
promise identical return values. Declare `effect_policy="non_replay_safe"` for
operations whose effects must not be repeated, or `effect_policy="none"` for
read-only operations. Newly admitted MCP bindings also default to replay-safe;
existing top-level local tool metadata can explicitly retain strict behavior.
Server `idempotentHint` annotations and nested metadata are not authorization.
Previously saved MCP bindings without a tool policy keep their original strict
behavior. No new MCP authoring configuration is required. Readers predating this
internal policy field reject new MCP bindings; upgrade readers and writers
together before admitting them. After such bindings exist, do not roll back only
the SDK reader or run mixed old/new readers against those bindings.

Explicit policies from tool-owning capabilities remain in
force; the ordinary-tool default does not change a shell command's declared
policy.

When ongoing Checkpoint recovery is disabled, new replay-safe calls use native
tool execution without a per-tool durable claim, heartbeat, or result receipt.
Authorization, tool budgets, cancellation and result processing still apply.
With Checkpoint recovery enabled, the existing tool receipts remain necessary:
a tool may have published a result before the whole parallel group reaches its
next checkpoint. Recovery preserves that observed result instead of replacing it
with a different value from another safe invocation. It uses the original
model-produced tool call, not a new request to regenerate its arguments. Previously persisted tool receipts remain authoritative: confirmed
results and failures are reused, and unresolved effects are not silently treated
as completed. A recovered ordinary tool keeps its admitted effect policy even if
the host's default has since changed; unrelated same-revision configuration
continues to use the current declaration.

Keep `CommitPolicy.sync()` with Execution checkpoints when a replacement worker
must recover the existing execution. `CommitPolicy.terminal()` without ongoing
checkpoints is a different durability choice, not an equivalent recovery mode.
Idempotent tools alone do not make an uncommitted execution recoverable.

## Capability and service ownership

Runtime capability declarations are imported from `linktools.ai.capability`,
including `SessionCapability` and `TraceCapability`. Runtime binds its checkpoint
hooks internally; explicit native Harness `StepPersistence` declarations remain
supported for an independently managed store.
`linktools.ai.runtime` owns Runtime entry points, services, and the
`RuntimeFeatures`, `RuntimeFeaturesSource` and `RuntimeFeaturesResolution` contracts; it does not
provide duplicate capability exports.

A borrowed live source can be shared across Runtime instances while its external
owner keeps its AssetStore open. `await source.resolve()` is inspection-only;
pass the source itself to Runtime. Runtime binds
isolated `ConversationService` and `TraceService` instances for each run.
The native message models and continuation algorithm are reused, with a fresh
native run ID for each execution attempt. The built-in declaration is bound to
the [atomic node-boundary adapter](atomic-native-step-boundaries.md); custom
`StepPersistence` subclasses retain their own hooks and separate writes.
`MetricsService` owns one producer recording lifetime over a borrowed
`MetricRecorderProvider` and enriches observations without creating a second
queue. Agent and each independent TaskEngine own separate recorders; Evaluation
borrows its TaskEngine.
Conversation, Checkpoint and Trace persistence owners keep their existing
module-specific reads, buffers and commit boundaries.

Tool-owning capabilities supply their tool declarations and native binding together.
`MemoryCapability`, `ShellCapability` and `FileSystemCapability` contribute ordinary Agent tool
candidates: the default `allow_tools=("*",)` includes available tools, and explicit
`allow_tools` or the candidate filter can narrow them. Runtime owns the borrowed storage
or workspace, not a second tool-name registry. An admitted execution retains its captured
Memory scope. Later runs and model steps use current tool declarations; removing
a declaration does not resurrect its tools from the execution binding.
Imported execution contexts keep their isolated captured memory; they do not acquire the
host's current scope. An ordinary business tool using a memory tool's name is not silently
replaced when an imported context enables memory.

Skill discovery and delegation use `allow_skills` and `allow_subagents`, respectively.
Planning uses the invocation's independent `planning` / plan-mode setting, so `write_plan`
can remain available with empty `allow_tools`. These are not ordinary tool-name selectors.

Module storage routes are validated during Runtime or read-only assembly,
before storage initialization. Invalid route values do not start storage I/O.
Session identity and combined execution-history queries remain owned by
`SessionService` and `ExecutionHistoryService` respectively.

## Optional execution persistence

Retained execution history, interrupted-execution recovery and detailed trace
are separate, explicit Runtime-scoped options. Passing durable storage alone does not
enable them. Automatic metrics use the independent `Runtime.open(metrics=...)`
resource described below. Supply one `RuntimeFeatures` declaration or
its borrowed `RuntimeFeaturesSource` through `features`. New runs use current
native hooks and declarations. Business tools, MCP and Skills resolve current
candidates again at each model step and call. An already admitted call or saved
result retains its original identity and effect receipt.

```python
from linktools.ai.runtime import RuntimeFeatures
from linktools.ai.capability import TraceCapability

chat = RuntimeFeatures("chat", defaults={"execution": {"retain_history": True}})
chat.agent("default", model="default")
# Runtime.open(..., features=chat) retains standalone context and supports execution forks.

persistent_work = RuntimeFeatures("persistent-work", defaults={"execution": {"checkpoints": True}})
persistent_work.agent("default", model="default")
persistent_work.capability(TraceCapability())
# Runtime.open(..., features=persistent_work) supports recovery and audit.
```

`defaults["execution"]["retain_history"] = True` retains committed model context for future turns and
execution forks. Session creation, listing, resume, metadata, and display history
are enabled by the default `SessionCapability`, independently of Conversation.
Register `SessionCapability(enabled=False)` at Runtime scope to disable Session
operations explicitly; no manual enable registration is needed by default. Resume still
requires available committed context: an unretained completed turn makes Session
history unavailable, and later resume or Session fork fails with
`SESSION_HISTORY_UNAVAILABLE` rather than silently losing context. Enabling
History retention enabled later cannot reconstruct that missing history. Execution forks
require an admitted conversation guarantee; checkpoint or trace data alone does
not grant it.
`defaults["execution"]["checkpoints"] = True` retains committed native snapshots.
It also saves accepted input and model tool-call frontiers
before tool dispatch. Runtime creates and closes the default native adapter over
Persistence's Execution SQL resource, whether Runtime owns or borrows Persistence.
It never creates a separate database or invents durable storage for a memory route.
Native SQL Session checkpoints have their own `SessionCapability(checkpoints=True)` opt-in.
An explicit `store=...` is borrowed; custom native `StepPersistence` declarations
retain their existing hook behavior and caller-owned store lifetime. Hosts can use
`await persistence.create_step_store()` for a separately managed same-group adapter,
or `SqlStepStore(engine, namespace="app", tenant_id="default")` over an externally
provisioned SQL database. Runtime does not create or migrate production schemas.
`TraceCapability()` retains execution transcript, step facts and model interactions;
trace alone cannot resume an interrupted run. Register the combination required
by the application. Each capability requires Runtime scope; duplicate registrations
of the same built-in feature are rejected.

Admission freezes the execution's conversation, checkpoint and trace guarantees.
Reopening with a different capability set does not upgrade, downgrade or
reinterpret that execution, including idempotent start replay. Runtime-wide
request policies, such as rate limits, still use current host configuration.
TaskEngine and Evaluations are Runtime-bound domains, not capability wrappers;
independent advanced composition contexts remain available. TaskEngine recovery
is explicit; binding or opening it does not launch pending graphs. Shared storage provisioning is independent of producer activation.

### Automatic Runtime metrics

`metrics=` accepts a `MetricRecorderProvider`, whose no-argument `recorder()`
creates an independent scope. A `Metrics` dataset naturally supplies a
synchronous recorder; a host provider can publish without a producer-side SQL
dataset. Supply it once to Runtime for its bound producers:

```python
async with Runtime.open("app", storage=storage,
    features=group, metrics=metrics,
) as runtime:
    engine = await runtime.tasks.create(*tasks)
    ...
```

`Runtime.open(metrics=...)` records Agent observations and configures bound
Task engines to record Task observations, including evaluation execution.
Each producer owns its recorder and drain lifecycle; Runtime closes its bound
domains in dependency order without closing the caller-owned dataset, database
engine or cache. Independently opened Task engines accept `metrics=...` too.
`metrics=None` disables automatic recording; application calls on the dataset
remain available. Read-only history and snapshots never activate recording.
Host providers own their delivery policy; a conversation turn does not force
unrelated metrics delivery. See [provider ownership and migration](storage-caching.md#automatic-metrics-providers).

`TraceCapability()` retains structured execution evidence and model-request
metadata without original HTTP bodies. Opt into
`TraceCapability(record_http_bodies=True)` for transport diagnostics; original
request/response bodies can repeat whole prompts and contain sensitive content.
Checkpoint recovery keeps its structured context independently of this option.

### Module storage and cache configuration

`StorageRoute` and `StorageRetentionMode` are imported from `linktools.ai.storage`.
A route bundles its backend with an optional borrowed hot-read cache, for example
`StorageRoute.sqlite("state.db", cache=cache)`. Cache identity is not part of
persistence identity. Session and Conversation use the root `PersistenceStorage`
resource; `defaults["execution"]["retain_history"] = True` only selects context retention. Set
`PersistencePlan(conversation=route, ...)` to customize that domain.
For plan-based construction, caches live on the routes rather than a second
`PersistenceStorage` cache argument. Convenience factories such as
`PersistenceStorage.sqlite(path, cache=cache)` apply the cache to their generated routes.

`PersistencePlan(checkpoint=route, trace=route, ...)` configures Runtime control
and Trace storage. Runtime-owned Execution checkpoints use the Execution SQL
group; native `StepPersistence(store=...)` borrows its store from the caller. Native snapshots are not also written to a
Runtime checkpoint archive. The Checkpoint
control route retains approvals, external results and the single tool-effect/result
ledger, and shares the execution transaction group. The native snapshot store may
be separate: its successful write is confirmed before terminal state is published.
Omitted Runtime routes inherit the execution backend and cache. An explicit route
supplies the complete resource; `cache=None` disables its hot-read cache.
A separate root Conversation route
uses durable admission and recoverable prepared terminal handoffs rather than
single-transaction deferred turns. Shared SQL engines, caches, and object stores
remain borrowed resources.

For an embedded ACP workspace using SQL sessions and the default workspace
tools, explicitly configure Session checkpoints and supply your host's session
authorization policy. Keep Conversation, Step and tool receipts in the same SQL
storage group:

```python
features.capability(SessionCapability(checkpoints=True), scope="runtime")
application = ACPApplication.for_workspace(
    workspace,
    features=features,
    storage=PersistenceStorage.sqlite(database_path),
    authorization=host_session_authorization,
)
```

With `SessionCapability(checkpoints=True)`, the Session owner selects its Step
adapter from Persistence. The pre-existing split SQL profile remains limited to
plain text or a single fixed approval tool; other tool profiles use one SQL storage
group for Conversation, Step and tool receipts.

Text-only sessions and supported read-only tool configurations do not require
checkpoints. The Execution defaults and commit policy apply independently from native ACP sessions. To
supply coordination, use `PersistenceStorage(..., coordination=cache)` or its
convenience factories. A cache attached only to storage does not enable turn or
stream coordination.

Hosts can register a synchronous callback with
`runtime.sessions.observe_turns(handler)` and unsubscribe with the returned
function. The callback receives a `SessionTurnNotice` for confirmed admission,
display-only tool progress, or confirmed release observed by this Runtime.
Schedule any transport I/O outside the callback. These notices are best-effort,
not a remote subscription or a history feed; a missing notice does not prove a
turn has not run. Read current state through an authorized session API. The
SDK does not choose a transport or use notices for turn ownership.

ACP uses absolute working directories at its protocol boundary. Runtime keeps
workspace-relative session directories; a session with no directory uses the
workspace root. List filtering matches that effective directory, and loading
replays the stored session without changing its directory.

`PersistenceStorage(..., coordination=cache)` explicitly supplies shared turn
coordination and live streams. The execution route cache only serves hot
execution record reads. Session metadata/display and Conversation content
use the Conversation route cache; shortcut storage factories apply the supplied
hot cache to their routes. Pending-turn visibility comes through the explicit
coordination channel, not through the hot cache.
A module resource override cannot create a separate producer ownership
namespace. Pass the shared Persistence to `History.open(persistence=...)` and
`Snapshot.create(persistence=...)` to read and export all custom routes without
activating Agent hooks or Metrics recorders.
Restored portable generations use their local routes and caches.

Storage resource groups are established independently of selected features to
preserve atomic recovery and historical reads. Local SQLite initializes its own
schema; server SQL schemas require explicit provisioning. Unselected modules do
not write new business archives or start observation workers.

### Subagent file transfer

By default, `delegate_task` does not advertise or accept `files`. A host can
enable transfers of Workspace-relative files with
`features.capability(SubagentCapability(allow_files=True))`. The local
`lt ai web` command explicitly enables it. Delegation
itself is unchanged, and recovery of an already admitted call still uses its
retained arguments rather than applying the current tool schema.

### Retry and model output recovery defaults

`AgentSpec.tool_retries` and `AgentSpec.output_retries` default to `None`, as do
omitted fields in declaration payloads. `RuntimeFeatures` supplies defaults of
`3` for both; configure them through the namespaced defaults map:

```python
features = RuntimeFeatures("application", defaults={
    "agent": {"tool_retries": 5, "output_retries": 2},
    "execution": {"auto_recover": False, "model_output_retries": 1},
    "stream": {"output_preview_field": "message"},
    "custom.search": {"timeout": 10},
})
```

`execution.model_output_retries` is a non-negative integer (default `1`,
`0` disables new corrections). The budget counts additional model requests
per execution and is counted from existing checkpoint request records after
restart. The built-in reason is a confirmed output-limit cutoff. Corrections
require native checkpoints and never replay tools or resend a request with
unknown delivery. This option neither enables checkpoints nor changes
`agent.output_retries` (normal output validation).

Use `execution.model_output_retry_prompts` to map reason codes to
host-authored prompts. For example, this overrides the built-in cutoff prompt:

```python
defaults = {
    "execution": {
        "checkpoints": True,
        "model_output_retries": 1,
        "model_output_retry_prompts": {
            "output_token_limit_exceeded": (
                "Return only the final result in the required format. "
                "State each finding once and stop when the result is complete."
            ),
        },
    },
}
```

An application can add a reason by configuring its prompt and raising
`AIError(ErrorCode.MODEL_RESPONSE_INVALID, safe_details={"phase": "model_response", "reason": ...})`
from an output capability handling a completed text/thinking response. The SDK
injects the selected prompt only on a corrective request, saves it with the
checkpointed request, and does not forward the error body. A terminal cutoff
reports `safe_error_details["reason"] == "output_token_limit_exceeded"`.
Transport failures, refusals, and tool-call responses are not eligible for
correction. A cutoff is not itself proof of repetitive output.

An optional `stream.output_preview_field` selects a top-level string from structured
output for live display; it does not change output validation or the stored
Agent binding. Omit it to disable structured previews.

Custom namespaces are retained for their owning consumers. Agent retry defaults
are validated when the compiler consumes the `agent` namespace. Omitted keys
use the shared default of `3`; explicit Agent values, including `0`, win.
The compiler resolves these values before creating a durable binding.
The declaration owns its immutable default settings, and restoring an execution uses its saved
resolved values even if a later Runtime has different defaults.

Drain active work and upgrade all Runtime readers and writers sharing a namespace
before admitting executions with the new defaults. Superseded pre-release record
shapes and mixed-version operation are not supported.

Without retained history, checkpoints or trace, ordinary execution keeps authorization, idempotency,
producer ownership, cancellation, terminal results and durable tool-effect
records. Model and tool progress still streams. Local history is available while
its existing staging owner is retained, and is unavailable after release or in
an independent reader. With Conversation enabled, read committed conversation through Session history.
Intentional approval/deferred waits retain the continuation needed to resume;
prepared cross-store terminal handoffs also retain their required evidence.
These boundaries do not enable arbitrary restart after a process crash.

`recover()` continues interrupted execution only when its admitted guarantee
includes restart checkpoints. Otherwise it raises `CAPABILITY_REQUIRED_MISSING`;
unresolved tool effects retain their stronger recovery diagnostic. It does not
silently convert recovery into cancellation. `RuntimeFeatures(..., defaults={"execution": {"auto_recover": True}})`
opts into startup Execution reconciliation; it does not grant a missing execution
guarantee or change explicit Session and Task Graph recovery.

`Runtime.handoff()` requires durable Execution and Checkpoint routes. Every active
producer must have been durably admitted with native restart checkpoints; current
policy changes do not rewrite that guarantee. An idle Runtime needs no checkpoint
capability. Volatile pending turns and producers without an admitted checkpoint
guarantee report `CAPABILITY_REQUIRED_MISSING` before closing. Unfinished admission
reports retryable `RUNTIME_DEPENDENCY_NOT_READY`; retry after it settles. Rejection
leaves the Runtime usable. Trace publication policy does not define handoff
eligibility.

For an ordinary Agent without restart checkpoints, explicit
`execution.cancel(force=True)` may safely revoke the producer after cancellation
has blocked new tool admission and all tool-effect claims are settled. It closes
the control head and commits cancellation before releasing the Session. A late
model response cannot overwrite that terminal result. This is explicit
revocation, not proof that a remote process or provider physically stopped.
Ordinary cancellation without force retains its owner-settlement behavior.
Live claims and unknown external effects keep cancellation unresolved; force
does not bypass explicit effect resolution. Delegated calls use the same authorized recursive cancellation path. Task-owned
execution trees retain their existing cancellation ownership.

Low-level implementations of the module-exported `ExecutionBackend` protocol
must accept `cancel(execution, *, force=False)`. An implementation that does not
support explicit revocation can ignore the keyword and keep returning its
existing confirmation outcome. It must not claim completion from force alone.

### Independent commit boundaries

Import `CommitPolicy` from `linktools.ai.core`. Its factories are
`CommitPolicy.sync()`, `CommitPolicy.terminal(buffer=None)`, and
`CommitPolicy.batch(buffer=..., batch_size=..., flush_interval=...)`. Terminal's
optional keyword-only buffer provides `append/read_batch/ack`; it has no timer
or batch threshold. Sync does not accept a buffer. The policy borrows, never
closes, the backend and does not configure hot-read caching or coordination.

| Owner | Commit policy | Required source boundary |
| --- | --- | --- |
| Execution | sync (default), terminal | Admission/control where required; canonical terminal outcome |
| Trace | sync, batch (default 128 / 3 seconds), terminal | Selected projection prefix and guarded terminal seal |
| Explicit `CapabilityPersistence` writer | sync, batch, terminal | Its own source confirmation; compatible terminal prefixes join the existing transaction |
| Conversation | Fixed terminal context/cursor handoff | Retained turn and corresponding Execution outcome |
| Checkpoint / Task / tool effects | Existing safety and ownership boundaries | Cannot be deferred by optional payload policy |
| Metrics dataset | Synchronous source/query | Automatic delivery belongs to its independent provider |

Batch without a buffer awaits source publication and creates no hidden queue.
Terminal without a buffer preserves owner-local staging. With a buffer, Execution,
Trace and explicit capability writes freeze actual business payload bytes; a
successful append is admission, not source durability. They keep separate scopes
even if they share a backend. See [payload and failure contracts](storage-caching.md#runtime-observation-publication).

`RuntimeFeatures(execution_commit=CommitPolicy.sync())` is the default: new turns use
durable admission even when coordination is configured. Execution timing is
independent of Conversation retention and Session activation. Set `RuntimeFeatures.execution_commit` at construction to replace that default.
`Runtime.open` has no separate execution commit parameter or buffering mode.
Shared admission ownership and idempotency coordination remain active for all
policies, including a sync caller joining an already-admitted terminal-policy turn.

Deferred admission requires explicitly configured `coordination`, compatible
storage routes and an eligible ordinary native turn. With durable Trace, the
Trace policy must be terminal and **at least one of the Execution or Trace
policies must have an explicit buffer**. Thus Execution terminal(buffer) with
Trace terminal(), or Execution terminal() with Trace terminal(buffer), can be
eligible. Both terminal policies without buffers retain their existing
source-first Trace admission. Trace sync/batch, Task ownership, recovery and
other required source dependencies do not become pending merely because
Execution selects terminal. Without Trace, the existing eligible
Execution-terminal path without a payload buffer remains available.

```python
from linktools.ai.capability import TraceCapability
from linktools.ai.core import CommitPolicy
from linktools.ai.persistence import PersistenceStorage
from linktools.ai.runtime import RuntimeFeatures

features = RuntimeFeatures(
    "traced-chat", defaults={"execution": {"retain_history": True}},
    execution_commit=CommitPolicy.terminal(buffer=write_buffer),
)
features.agent("default", model="default")
features.capability(TraceCapability(commit=CommitPolicy.terminal(buffer=write_buffer)))
# write_buffer and coordination are explicitly supplied, host-owned resources.
# Register the model binding, then open Persistence and pass it to Runtime.open().
storage = PersistenceStorage.sqlite("chat.db", coordination=coordination)
```

Eligible deferred turns freeze inputs, instructions, result and audit data before
source publication. Retained final Conversation context is included even without
Trace; disabling retention does not retain extra history merely for buffering.
New large-object bytes are materialized at their owning source preparation
boundary. Necessary durable admission or promotion still prepares the required
control/context; it is not a fallback that writes rejected optional output.

Trace terminal() retains optional observations in existing process-local staging;
terminal(buffer) admits immutable projection and content-dependency bytes. A fixed
terminal prefix joins the canonical success, failure or cancellation transaction.
Explicit publication and genuine checkpoint/tool-effect boundaries can require
earlier source work. After a terminal plan freezes a prefix, ordinary Trace
flush/close cannot publish it independently to bypass unresolved terminal control.

Checkpoint uses the same transaction resource as Execution. The durable
Execution Trace mode described above also requires a shared resource; a split
Trace route cannot admit an Execution that uses that atomic policy. Ordinary
SQL session turns can route optional Trace independently: the session neither
uses it as recovery evidence nor waits for a write. Dropped observations do not
change the session result. Conversation otherwise follows its existing same-group
atomic transaction or prepared cross-store handoff. Neither one transaction nor
fewer optional projections implies one SQL statement or fewer network operations.

Buffer rejection is not a provider failure to retry. Trace, terminal-buffered
Execution and buffered capability owners can settle a known rejection as FAILED/CANCELLED using
only verified accepted facts for already-admitted control; unknown append/source results retain their original identities until
readback. Canonical source confirmation precedes exact-ID acknowledgement, whose
failure remains cleanup rather than reversing the business result. Working reads
still use existing local staging, not a new Redis authority. Authorization,
idempotency, producer fences, Task ownership, effect receipts and recovery
checkpoints keep their source requirements; a cache cannot recover an uncommitted
turn after process loss. Metrics best-effort delivery is separate and cannot
suppress Trace failure.

Multiple Runtime instances need shared turn coordination for provisional live
turns. Missing coordination or required groups retain ordinary durable admission;
Runtime does not substitute private coordination. Remote preview is provisional.
Result completion and unknown-commit resolution use authoritative storage, and a
lost lease never permits two canonical terminal results.

## Live resolution, identity and lifecycle

- `await features.resolve()` exposes current registrations in
  `resolution.contributions`, including each contribution's
  `scope`. `AgentCompiler.filter_capabilities` returns only Agent candidates;
  Runtime-scoped policies never invoke the selection callback.
- The existing `id`, `revision`, and `config` registration arguments remain
  available. Anonymous native instances need an explicit registration `id`.
  Native IDs must not collide across runtime policies or selected capabilities,
  or use the reserved `linktools.` prefix. Native combined capabilities are
  supported, including anonymous leaves. Runtime policies must not defer loading.
- The declaration source stays live for every capability kind. Later registrations
  and loader replacements affect subsequent resolution without restarting Runtime.
  Complete native hooks resolve for each new run; business tools, MCP and Skills
  resolve at each model step and call. A resolution's Asset versions validate that
  read, while already admitted calls and receipts keep their original identity.
- Runtime policies are current host configuration, outside durable Agent binding
  identity. Reopening uses the newly supplied host policies while restoring
  historical Agent behavior. Put model-visible, versioned behavior in Agent scope.
- For native Checkpoint and Trace ordering, use the `StepPersistence`
  and `TraceCapability` types in `requires`, `wraps` and `wrapped_by` declarations.
  Execution retention is managed internally, not a public SDK ordering target.
  Use types rather than declaration instances: native lifecycle composition can
  replace an instance. Trace itself keeps the declaration separate from the
  run's `TraceRun` handle in `AgentContext`.
- Native hook ordering, `for_agent` and `for_run` remain in effect. Instances are
  shared by default; per-run copies should retain the shared backend. Acquire
  owned resources in `wrap_run`, not `for_run`. Runtime does not close an
  externally owned backend. Host lifecycle replacements must preserve the
  nondeferred, unique and nonreserved native-ID constraints; registration
  validation does not police arbitrary replacement instances.

## RPM and TPM without a backend dependency

The [executable example](../examples/runtime_rate_limits.py) implements an
application-owned `GlobalRateLimit` with a local asynchronous rolling window.
It requires no Redis package, model configuration or LinkTools backend
protocol. Run it with `python linktools-ai/examples/runtime_rate_limits.py` after
installing the package; its demonstration uses an offline native `FunctionModel`.

It admits a request only when both quotas have room:

- RPM reserves one logical request before calling the native handler
- TPM reserves a positive token allowance before dispatch. A host callback can
  compute the allowance from request/model/context metadata instead of a fixed
  value
- Admission is atomic across both limits. Cancellation while queued admits
  nothing; cancellation or failure after admission keeps the unknown token charge
- Observed usage can increase a reservation into debt. The example never refunds
  below its estimate, since a provider can charge against a requested output
  ceiling rather than the final output length
- Active-stream token reservations remain held. Completed/failed reservations
  remain charged for a further minute; this intentionally overestimates usage
  rather than expiring an unknown long-running request

Share one limiter instance to share its quota across Agents or Runtime instances
in the same event loop. A matching quota label alone does not share counters.
For multiple processes, supply an application-owned distributed implementation
with atomic quota admission, expiry and cancellation semantics. A semaphore only
limits concurrency; it does not enforce RPM or TPM.

The sample is a conservative workload quota, not an exact reproduction of a
provider's rate-limit algorithm. Set a reservation that covers the input, tool
schemas and expected maximum output, and enforce an appropriate output ceiling.
Underestimates can exceed TPM before usage is observed; recording debt cannot
undo that request. Provider limits may use different input/output/cache token
weights, model families, project/credential pools or output reservation formulas.
Choose the shared quota key explicitly according to the provider account policy.

## Native request and usage data

`wrap_model_request(ctx, request_context=..., handler=...)` receives public native
objects; no LinkTools adapter is needed:

- `ctx.deps`: principal, namespace, execution/session identifiers, application
  context and correlation data
- `request_context.model`: native `system`, `model_name` and model settings;
  `request_context.model_id` can be `None` when Runtime supplies a model instance
- `request_context.messages`, `model_settings`, and `model_request_parameters`:
  current messages, settings, tool definitions and instructions
- A successful handler result is a `ModelResponse` with per-response `usage`,
  including input/output and cache token counters. Run-context usage is cumulative
  and its update timing depends on the native lifecycle; it is not a replacement
  for request-level settlement. No public usage is guaranteed on errors or
  cancellation, and zero counters need not mean a free request

Native hooks can transform request settings/model or the response and its usage.
An estimate at wrapper entry is not guaranteed to describe final on-wire input;
coordinate the host's hook ordering and estimation policy. Native `count_tokens`
is model-dependent, may make a separate provider request and is not a universal
local tokenizer. The example never uses private native usage ledgers.

## Streaming, retries and cancellation

`wrap_model_request` remains active through stream consumption and closure.
Release concurrency permits in `finally` or an asynchronous context manager, but
do not refund a rate-window charge merely because a stream closed. Cancellation
of an acquisition must not release another request's permit. Waiting is
cancellable through Runtime cancellation/deadlines; `wait(timeout_seconds=...)`
alone only stops observing an execution.

The hook covers a logical Agent request. LinkTools transport retries and
provider-internal retries happen below it; compaction summary model calls bypass
it. A strict provider-attempt rate limit therefore needs provider/transport-level
integration. Call the native handler once; do not retry it in a loop.

`wrap_tool_execute` is available on the same capability, but logical tool calls
are not necessarily new external effects or cache misses. Do not hold a shared
model permit across a whole run or a delegating tool while a child waits for the
same permit. Use separate pools or limit the actual leaf work.

Runtime-scoped capabilities remain trusted host Python, not an authorization or
sandbox boundary. Use managed `RuntimeFeatures` tools/MCP when LinkTools
selection, effect tracking, authorization and sandbox lifecycle are required.

See the native [custom capability documentation](https://ai.pydantic.dev/capabilities/custom/)
for public hook signatures and lifecycle. Provider quota details are documented
by [OpenAI](https://developers.openai.com/api/docs/guides/rate-limits) and
[Anthropic](https://platform.claude.com/docs/en/api/rate-limits).

### Observation batch timing

`TraceCapability(commit=CommitPolicy.batch(buffer=buffer, batch_size=128, flush_interval=3.0))` controls observation-only
flush pressure (counted in observation boundaries) and maximum scheduled delay
in seconds when `commit.buffer` supplies `append`, `read_batch` and `ack`. Each run owns
an independent payload scope: entries contain immutable projection bytes and selected
content dependencies, not flush markers. Admission is awaited, rejected/unknown
admission does not fall back to source writes, and source-confirmed IDs alone
are acknowledged. Source success is independent of retryable buffer-ack cleanup.
Size adapter capacity for real bytes and drain old marker producers before upgrading.
Terminal policies can use the same buffer capability without batch scheduling.
A **batch** policy with `buffer=None`
awaits publication at each observation boundary; timing options do not create a
hidden Runtime queue. A lower threshold or interval can make partial trace
visible sooner at the cost of more writes.
Explicit flush, tool-effect, checkpoint and terminal safety boundaries can
publish earlier and cannot be delayed by these options. Cache configuration does
not weaken those boundaries.

Automatic Metrics uses `metrics=provider` independently of Trace scheduling.
A `Metrics` dataset provides synchronous recording; host providers choose their
own bounded delivery and consumer batching. There is no SDK Metrics timer or
shared Trace/Metrics threshold. Explicit flush, close and required safety
boundaries remain owner-local, and closing a recorder never closes its provider.

## Optional atomic persistence

Runtime-scoped native capabilities can opt into the structural
[`CapabilityPersistence` protocol](capability-persistence.md) to submit run-local
writes using `storage` and `commit`. Compatible participants share actual
transactions; the guide specifies failure, forced-boundary and recovery limits.

## Native recovery boundary

Recovery resumes the latest snapshot actually committed by upstream StepPersistence.
If a model has returned but an inner hook fails before that response is saved, Trace
may contain the response while recovery still starts from the preceding request.
That request can be sent to the model again, with additional cost and potentially
a different response. Runtime does not manufacture a newer snapshot from Trace.

A logical execution retains its execution ID across recovery; each `Agent.run`
attempt receives a new native run ID. Tool authorization, permitted result
projections and UNKNOWN effects remain in one Runtime tool-operation record.
Result retention still follows `ToolResults` and the admitted privacy policy;
knowing an effect completed does not authorize saving its original payload.
The native tool-effect
view projects that same record rather than maintaining a second outcome ledger.
A completed tool is not blindly repeated when an attempt is recovered.

`capture_frontier=False` is upstream's coarser default, not an equivalent substitute
for pre-tool frontier retention. The Runtime-bound built-in capability prepares
the events and snapshots belonging to one node boundary and confirms their short
atomic commit before emitting `SnapshotSaved`. Completed model responses retain
their own save point. Tool admission and known outcomes remain explicit effect
boundaries. A separate caller-owned store or custom capability retains its
documented split-write behavior; it is not silently treated as a shared SQL
transaction. See [native turn boundaries](atomic-native-step-boundaries.md).

## Native checkpoint message extensions

Runtime retains the original StepPersistence declaration and native snapshot records. For host-only referenced inputs, its borrowed StepStore view carries existing Asset version and loader descriptors in native TextContent metadata, then restores them before Runtime continuation. Referenced bytes are still fetched through the admitted principal's authorized loader for each provider request and are not copied into snapshots.

The `linktools-content` metadata entry with `type: runtime-reference` is reserved for that descriptor envelope. Ordinary metadata and nested tool-result JSON are not traversed or treated as references. Native callers outside Runtime need the corresponding host input adapter; the unmodified SDK serializer alone only retains the TextContent summary of a host subclass.
